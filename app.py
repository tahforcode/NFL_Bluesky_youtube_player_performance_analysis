"""NFL toxicity dashboard (Streamlit).

Run on the team VM (this is the only command you need):
    pip install streamlit plotly pandas scipy requests
    streamlit run app.py --server.port 8501

Reads the classified YouTube part files and Aiden's Bluesky folders, and downloads
game results, times and attendance from ESPN's public API into ~/data/games.csv.
The ESPN file is reused for GAMES_MAX_AGE_HOURS, then refreshed automatically.
The sidebar "Reload data" button re-reads new classified posts and refreshes ESPN.
"""

import glob
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from scipy.stats import mannwhitneyu, spearmanr

# ---- Settings: change these paths if your folders are elsewhere ----
YOUTUBE_DIR = "~/data/youtube/classified"             # part-*.csv.gz files
BLUESKY_DIR = "~/data/bluesky/classified/processed"   # <date>/<team>/{low,high}_toxicity.jsonl
PLATFORMS = ["YouTube", "Bluesky"]
THRESHOLD = 0.5
GAMES_CSV = "~/data/games.csv"
# Hosted copy: a snapshot of the classified posts that ships with the app (see build_snapshot below)
APP_DIR = Path(__file__).resolve().parent
SNAPSHOT = APP_DIR / "snapshot" / "posts.parquet"   # separate from ~/data
if SNAPSHOT.exists() and "--snapshot" not in sys.argv:
    GAMES_CSV = str(APP_DIR / "snapshot" / "games.csv")
GAMES_MAX_AGE_HOURS = 12   # re-download ESPN data when games.csv is older than this
SEASON = 2026
SEASON_START = "2026-09-01"
TZ = "America/New_York"
MIN_DAY_POSTS = 50    # hide days with fewer posts than this (e.g. the Oct 13-24 gap)
MIN_GAME_POSTS = 10   # minimum posts in the 24h window for a team-game to count in RQ2
MIN_COVERED_DAY = 1000  # RQ1: a day counts as classified on a platform if it has at least this many posts
MIN_WEEK_POSTS = 20  # RQ1: minimum posts about the home team in the 7 days before kickoff
BOOTSTRAP_N = 10_000
COLORS = {"YouTube": "#d62728", "Bluesky": "#1f77b4"}

st.set_page_config(page_title="NFL Fan Toxicity", layout="wide")


# ---------------------------------------------------------------- data loading
BLUESKY_TEAMS = {
    "49ers": "SF", "bears": "CHI", "bengals": "CIN", "bills": "BUF", "broncos": "DEN",
    "browns": "CLE", "buccaneers": "TB", "cardinals": "ARI", "chargers": "LAC",
    "chiefs": "KC", "colts": "IND", "commanders": "WSH", "cowboys": "DAL",
    "dolphins": "MIA", "eagles": "PHI", "falcons": "ATL", "giants": "NYG",
    "jaguars": "JAX", "jets": "NYJ", "lions": "DET", "packers": "GB", "panthers": "CAR",
    "patriots": "NE", "raiders": "LV", "rams": "LAR", "ravens": "BAL", "saints": "NO",
    "seahawks": "SEA", "steelers": "PIT", "texans": "HOU", "titans": "TEN", "vikings": "MIN",
}
NFL_TEAMS = set(BLUESKY_TEAMS.values())  # the 32 team codes; anything else is not a team
TIME_KEYS = ["created_at", "createdAt", "indexed_at", "indexedAt", "timestamp", "time", "date"]
SCORE_KEYS = ["toxicity", "toxicity_score", "score", "tox", "detoxify_toxicity"]
ID_KEYS = ["uri", "post_id", "id", "cid"]
PLAYER_KEYS = ["players", "player_names", "mentioned_players"]
MIN_TEAM_POSTS = 500     # leaderboard: teams need at least this many posts
MIN_PLAYER_POSTS = 30    # leaderboard: players need at least this many mentions


def _find(rec, keys):
    """First matching key's value, also looking one level into nested dicts."""
    for k in keys:
        if rec.get(k) not in (None, ""):
            return rec[k]
    for v in rec.values():
        if isinstance(v, dict):
            for k in keys:
                if v.get(k) not in (None, ""):
                    return v[k]
    return None


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_youtube() -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(YOUTUBE_DIR).expanduser() / "part-*.csv.gz")))
    keep = {"created_at", "mentioned_teams", "is_toxic", "players"}
    frames = [pd.read_csv(f, usecols=lambda c: c in keep) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_bluesky() -> pd.DataFrame:
    """Aiden's layout: <date>/<team>/{low,high}_toxicity.jsonl. Team comes from the folder name."""
    rows = []
    for f in sorted(glob.glob(str(Path(BLUESKY_DIR).expanduser() / "*" / "*" / "*_toxicity.jsonl"))):
        p = Path(f)
        date_folder, team_folder = p.parent.parent.name, p.parent.name
        is_high = p.stem.startswith("high")
        # general keyword folders (e.g. "football", "nfl") are not teams: keep the post, no team
        team = BLUESKY_TEAMS.get(team_folder.lower())
        if team is None and team_folder.upper() in NFL_TEAMS:
            team = team_folder.upper()
        with open(f, encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                if not line.strip():
                    continue
                rec = json.loads(line)
                score = _to_float(_find(rec, SCORE_KEYS))
                players = _find(rec, PLAYER_KEYS)
                if isinstance(players, list):
                    players = "|".join(str(x) for x in players)
                rows.append({
                    "players": players if isinstance(players, str) else None,
                    "post_id": _find(rec, ID_KEYS) or f"{f}:{n}",
                    "created_at": _find(rec, TIME_KEYS) or f"{date_folder}T12:00:00Z",
                    "team": team,
                    # same rule as YouTube (score >= 0.5); fall back to Aiden's high/low split
                    "is_toxic": int(score >= THRESHOLD) if score is not None else int(is_high),
                })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # a post saved under several team folders becomes one row listing all its teams
    return (df.groupby("post_id")
              .agg(created_at=("created_at", "first"),
                   mentioned_teams=("team", lambda s: "|".join(sorted({x for x in s if isinstance(x, str) and x}))),
                   players=("players", "first"),
                   is_toxic=("is_toxic", "max"))
              .reset_index(drop=True))


@st.cache_data(show_spinner="Loading classified posts...")
def load_posts(use_snapshot: bool = True) -> pd.DataFrame:
    if use_snapshot and SNAPSHOT.exists():
        posts = pd.read_parquet(SNAPSHOT)
        for c in ["mentioned_teams", "players", "platform"]:
            posts[c] = posts[c].astype(object).where(posts[c].notna(), None)
    else:
        frames = []
        for platform, loader in [("YouTube", load_youtube), ("Bluesky", load_bluesky)]:
            df = loader()
            if not df.empty:
                frames.append(df.assign(platform=platform))
        if not frames:
            return pd.DataFrame()
        posts = pd.concat(frames, ignore_index=True)
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True, errors="coerce", format="mixed")
    posts = posts.dropna(subset=["created_at"])
    posts = posts[posts["created_at"] >= pd.Timestamp(SEASON_START, tz="UTC")]
    posts["day"] = posts["created_at"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    posts["is_toxic"] = posts["is_toxic"].astype(int)
    if "players" not in posts:
        posts["players"] = None
    return posts


def leaderboard(df, key, min_posts):
    """Posts, toxic posts and toxic share per team or player."""
    t = (df.groupby(key)["is_toxic"].agg(posts="size", toxic_posts="sum").reset_index())
    t["toxic_share"] = (t["toxic_posts"] / t["posts"] * 100).round(1)
    return t[t["posts"] >= min_posts]


@st.cache_data
def explode_teams(_posts: pd.DataFrame) -> pd.DataFrame:
    """One row per (post, team mentioned). Multi-team posts count toward every team."""
    p = _posts.assign(team=_posts["mentioned_teams"].fillna("").str.split("|"))
    p = p.explode("team")
    return p[p["team"].isin(NFL_TEAMS)]  # drops non-team labels like FOOTBALL or NFL


ESPN ="https://site.api.espn.com/apis/site/v2/sports/football/nfl"
FALLBACK_LENGTH = timedelta(hours=3, minutes=15)


def _espn_get(session, url, **params):
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return {}


def _utc(s):
    if not s:
        return None
    try:
        t = pd.Timestamp(s)
        return t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
    except (ValueError, TypeError):
        return None


def fetch_espn_games() -> pd.DataFrame:
    """One row per team per finished regular-season game, with times and attendance."""
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (CS415 class project)"
    progress = st.progress(0.0, text="Downloading game data from ESPN...")
    rows = []
    for week in range(1, 19):
        board = _espn_get(session, f"{ESPN}/scoreboard", dates=SEASON, seasontype=2, week=week)
        for ev in board.get("events", []) or []:
            comp = (ev.get("competitions") or [{}])[0]
            if not (comp.get("status") or ev.get("status") or {}).get("type", {}).get("completed"):
                continue
            teams = comp.get("competitors", []) or []
            kickoff = _utc(ev.get("date"))
            if len(teams) != 2 or kickoff is None:
                continue

            s = _espn_get(session, f"{ESPN}/summary", event=ev["id"])
            info = s.get("gameInfo", {}) or {}
            venue = info.get("venue", {}) or {}
            plays = [p for d in (s.get("drives", {}) or {}).get("previous", []) or []
                     for p in d.get("plays", []) or []] + (s.get("plays", []) or [])
            clocks = [t for t in (_utc(p.get("wallclock")) for p in plays)
                      if t is not None and kickoff <= t <= kickoff + timedelta(hours=6)]
            end_time, end_src = (max(clocks), "last_play") if clocks else (kickoff + FALLBACK_LENGTH, "kickoff+3h15m")

            for me, other in [(teams[0], teams[1]), (teams[1], teams[0])]:
                a, b = int(float(me.get("score", 0))), int(float(other.get("score", 0)))
                rows.append({
                    "game_id": ev["id"], "week": week,
                    "team": me["team"]["abbreviation"], "opponent": other["team"]["abbreviation"],
                    "home": me.get("homeAway") == "home",
                    "result": "W" if a > b else "L" if a < b else "T",
                    "team_score": a, "opp_score": b,
                    "kickoff": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end_time": end_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end_time_source": end_src,
                    "attendance": info.get("attendance") or comp.get("attendance"),
                    "venue": venue.get("fullName") or (comp.get("venue") or {}).get("fullName"),
                    "capacity": venue.get("capacity"),
                    "neutral_site": bool(comp.get("neutralSite", False)),
                })
            time.sleep(0.3)
        progress.progress(week / 18, text=f"Downloading game data from ESPN... week {week}/18")
    progress.empty()
    g = pd.DataFrame(rows)
    if g.empty:
        return g
    for col in ["attendance", "capacity"]:
        g[col] = pd.to_numeric(g[col], errors="coerce").astype("Int64")
    g["pct_capacity"] = (g["attendance"] / g["capacity"] * 100).astype("Float64").round(1)
    return g


@st.cache_data(show_spinner=False)
def load_games():
    """Use ~/data/games.csv if it is recent; otherwise download from ESPN and save it."""
    path = Path(GAMES_CSV).expanduser()
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < GAMES_MAX_AGE_HOURS * 3600
    if not fresh:
        try:
            new = fetch_espn_games()
            if not new.empty:
                path.parent.mkdir(parents=True, exist_ok=True)
                new.to_csv(path, index=False)
        except Exception as e:  # no internet, ESPN down, etc. -> fall back to the old file
            st.warning(f"Couldn't update ESPN data ({e}). Using the saved file if there is one.")
    if not path.exists():
        return None
    g = pd.read_csv(path)
    g["kickoff"] = pd.to_datetime(g["kickoff"], utc=True)
    g["end_time"] = pd.to_datetime(g["end_time"], utc=True)
    g["result"] = g["result"].str.upper().str[0]
    return g


@st.cache_data(show_spinner="Computing post-game toxicity...")
def post_game_shares(_team_posts: pd.DataFrame, _games: pd.DataFrame) -> pd.DataFrame:
    """RQ2: toxic share per team-game-platform in the 24h after the game ends."""
    by_team = dict(tuple(_team_posts.groupby("team")))
    rows = []
    for g in _games[_games["result"].isin(["W", "L"])].itertuples():  # ties are skipped
        tp = by_team.get(g.team)
        if tp is None:
            continue
        win = tp[(tp["created_at"] >= g.end_time)
                 & (tp["created_at"] < g.end_time + pd.Timedelta(hours=24))]
        for platform, sub in win.groupby("platform"):
            if len(sub) >= MIN_GAME_POSTS:
                rows.append({
                    "team": g.team, "opponent": g.opponent, "result": g.result,
                    "platform": platform, "kickoff": g.kickoff, "posts": len(sub),
                    "toxic_share": sub["is_toxic"].mean() * 100,
                })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Computing RQ1 (toxicity vs. attendance)...")
def rq1_table(_team_posts, _posts, _games, platforms):
    """One row per home game: toxic share in the 7 days before kickoff vs. attendance."""
    plats = list(platforms)
    tp_all = _team_posts[_team_posts["platform"].isin(plats)]
    by_team = dict(tuple(tp_all.groupby("team")))
    # days that count as classified on each selected platform
    counts = _posts.groupby(["platform", "day"]).size()
    covered = {p: set(counts[p][counts[p] >= MIN_COVERED_DAY].index) if p in counts.index.get_level_values(0) else set()
               for p in plats}

    home = _games[_games["home"].astype(str).str.lower().eq("true")
                  & ~_games["neutral_site"].astype(str).str.lower().eq("true")
                  & _games["attendance"].notna()].copy()
    rows, skipped = [], {"missing days": 0, "too few posts": 0}
    for g in home.itertuples():
        kick_day = g.kickoff.tz_convert(TZ).tz_localize(None).normalize()
        week_days = [kick_day - pd.Timedelta(days=k) for k in range(1, 8)]
        if not all(d in covered[p] for p in plats for d in week_days):
            skipped["missing days"] += 1
            continue
        tp = by_team.get(g.team)
        win = tp[(tp["created_at"] >= g.kickoff - pd.Timedelta(days=7)) & (tp["created_at"] < g.kickoff)] \
            if tp is not None else tp_all.iloc[0:0]
        if len(win) < MIN_WEEK_POSTS:
            skipped["too few posts"] += 1
            continue
        rows.append({"team": g.team, "opponent": g.opponent, "kickoff": kick_day, "week": g.week,
                     "posts": len(win), "toxic_share": win["is_toxic"].mean() * 100,
                     "attendance": int(g.attendance),
                     "capacity": g.capacity if pd.notna(g.capacity) else None})
    t = pd.DataFrame(rows)
    if t.empty:
        return t, skipped, None
    # attendance relative to the team's own average (reviewer's requirement)
    t = t[t.groupby("team")["team"].transform("size") >= 2].copy()  # need 2+ games to compare
    if t.empty:
        return t, skipped, None
    if t["capacity"].notna().all():
        t["pct_capacity"] = t["attendance"] / t["capacity"].astype(float) * 100
        t["attendance_dev"] = t["pct_capacity"] - t.groupby("team")["pct_capacity"].transform("mean")
        method = "percentage points of stadium capacity, relative to the team's average"
    else:
        t["attendance_dev"] = (t["attendance"] / t.groupby("team")["attendance"].transform("mean") - 1) * 100
        method = "% above or below the team's average attendance (capacity missing for some stadiums)"
    return t, skipped, method


@st.cache_data
def bootstrap_diff(yt_l, yt_w, bs_l, bs_w, n=BOOTSTRAP_N, seed=42):
    """95% CI for (YouTube loss - win) - (Bluesky loss - win), resampling team-games."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(x) for x in (yt_l, yt_w, bs_l, bs_w)]
    sims = [rng.choice(g, (n, len(g))).mean(axis=1) for g in groups]
    boot = (sims[0] - sims[1]) - (sims[2] - sims[3])
    observed = (groups[0].mean() - groups[1].mean()) - (groups[2].mean() - groups[3].mean())
    return observed, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def build_snapshot():
    """python app.py --snapshot  ->  snapshot/posts.parquet + snapshot/games.csv for the hosted website.
    Keeps only what the dashboard needs: no post text and no user IDs."""
    import shutil
    posts = load_posts(use_snapshot=False)
    if posts.empty:
        sys.exit("No classified posts found; check YOUTUBE_DIR and BLUESKY_DIR.")
    SNAPSHOT.parent.mkdir(exist_ok=True)
    cols = ["created_at", "mentioned_teams", "players", "is_toxic", "platform"]
    out = posts[cols].copy()
    out["created_at"] = out["created_at"].dt.floor("min")
    out["is_toxic"] = out["is_toxic"].astype("int8")
    for c in ["mentioned_teams", "players", "platform"]:
        out[c] = out[c].astype("category")
    out.to_parquet(SNAPSHOT, index=False, compression="zstd")
    games_src = Path("~/data/games.csv").expanduser()
    if games_src.exists():
        shutil.copy(games_src, SNAPSHOT.parent / "games.csv")
    size = SNAPSHOT.stat().st_size / 1e6
    print(f"Saved {len(out):,} posts to {SNAPSHOT} ({size:.1f} MB)")
    print("games.csv copied" if games_src.exists() else "No ~/data/games.csv yet; the website will download it from ESPN.")


if "--snapshot" in sys.argv:
    build_snapshot()
    sys.exit(0)

posts = load_posts()
if posts.empty:
    st.error("No classified files found. Check YOUTUBE_DIR and BLUESKY_DIR at the top of app.py.")
    st.stop()
team_posts = explode_teams(posts)
games = load_games()

# ---------------------------------------------------------------- sidebar
if st.sidebar.button("🔄 Reload data", help="Re-read classified posts and re-download ESPN games"):
    games_file = Path(GAMES_CSV).expanduser()
    if games_file.exists():
        os.utime(games_file, (0, 0))  # mark as old so ESPN is re-downloaded (old file kept as backup)
    st.cache_data.clear()
    st.rerun()

st.sidebar.title("Filters")
teams = sorted(team_posts["team"].unique())
team = st.sidebar.selectbox("Team", ["All teams"] + teams)
platforms = st.sidebar.multiselect("Platform", PLATFORMS, default=PLATFORMS)
dmin, dmax = posts["day"].min().date(), posts["day"].max().date()
dates = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if not isinstance(dates, (tuple, list)) or len(dates) != 2:
    st.stop()  # user is mid-way through picking a range
start, end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])

base = posts if team == "All teams" else team_posts[team_posts["team"] == team]
view = base[base["platform"].isin(platforms) & base["day"].between(start, end)]

st.title("NFL Fan Toxicity on YouTube and Bluesky")
st.caption(f"{team} · {', '.join(platforms) or 'no platform selected'} · "
           f"{start:%b %d} – {end:%b %d, %Y} · toxic = Detoxify score ≥ 0.5")

def stat_row(df, label=""):
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{label}Posts", f"{len(df):,}")
    c2.metric(f"{label}Toxic posts", f"{int(df['is_toxic'].sum()):,}")
    c3.metric(f"{label}Toxic share", f"{df['is_toxic'].mean() * 100:.1f}%" if len(df) else "–")


label = " + ".join(platforms) if len(platforms) > 1 else (platforms[0] if platforms else "No platform")
st.subheader(f"Totals: {label}")
stat_row(view)
if len(platforms) > 1:
    with st.expander("Breakdown by platform", expanded=True):
        for p in platforms:
            stat_row(view[view["platform"] == p], f"{p} · ")

tab1, tab_rq1, tab2, tab_top, tab3 = st.tabs(["Toxicity over time", "RQ1: Toxicity vs. attendance",
                                              "RQ2: After wins vs. losses", "Most targeted",
                                              "Daily post volume"])

# ---------------------------------------------------------------- tab 1
with tab1:
    measure = st.radio("Show", ["Toxic share (%)", "Number of toxic posts"], horizontal=True)
    daily = (view.groupby(["day", "platform"])
                 .agg(posts=("is_toxic", "size"), toxic_posts=("is_toxic", "sum"),
                      toxic_share=("is_toxic", "mean"))
                 .reset_index())
    daily["toxic_share"] = (daily["toxic_share"] * 100).round(1)
    daily = daily[daily["posts"] >= MIN_DAY_POSTS]
    if daily.empty:
        st.info("No days with enough posts for this selection.")
    else:
        y = "toxic_share" if measure.startswith("Toxic share") else "toxic_posts"
        fig = px.line(daily, x="day", y=y, color="platform", markers=True,
                      color_discrete_map=COLORS,
                      hover_data={"posts": ":,", "toxic_posts": ":,", "toxic_share": ":.1f"},
                      labels={"day": "", "toxic_share": "Toxic share (%)",
                              "toxic_posts": "Toxic posts", "posts": "Posts", "platform": ""})
        if games is not None and team != "All teams":
            for g in games[games["team"] == team].itertuples():
                d = g.kickoff.tz_convert(TZ).tz_localize(None)
                if start <= d <= end + pd.Timedelta(days=1):
                    fig.add_vline(x=d, line_dash="dot",
                                  line_color={"W": "green", "L": "red"}.get(g.result, "gray"))
            st.caption("Dotted lines: green = win, red = loss.")
        elif team == "All teams":
            st.caption("Pick a team in the sidebar to mark its wins and losses.")
        fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Days with fewer than {MIN_DAY_POSTS} posts are hidden.")

# ---------------------------------------------------------------- RQ1 tab
with tab_rq1:
    st.markdown("**Does a higher share of toxic posts in the week before a home game come before "
                "lower attendance?** One dot per home game. Uses all teams and the platforms picked "
                "in the sidebar; the team filter only highlights that team's games.")
    if games is None:
        st.info("ESPN game data isn't available yet. Press 🔄 Reload data in the sidebar.")
    elif not platforms:
        st.info("Pick at least one platform.")
    else:
        rq1, skipped, method = rq1_table(team_posts, posts, games, tuple(platforms))
        if rq1.empty or len(rq1) < 5:
            st.info(f"Not enough home games with all 7 prior days classified on "
                    f"{' and '.join(platforms)} ({0 if rq1.empty else len(rq1)} found). "
                    f"Skipped: {skipped['missing days']} for missing days, "
                    f"{skipped['too few posts']} for too few posts.")
        else:
            rho, pval = spearmanr(rq1["toxic_share"], rq1["attendance_dev"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Home games included", len(rq1))
            m2.metric("Spearman ρ", f"{rho:+.3f}")
            m3.metric("p-value", f"{pval:.3f}")
            if pval < 0.05:
                verdict = ("Significant **negative** correlation: supports the hypothesis." if rho < 0
                           else "Significant **positive** correlation: the opposite of the hypothesis.")
            else:
                verdict = "No significant correlation (p ≥ 0.05): the hypothesis is not supported."
            st.write(verdict)

            rq1["highlight"] = np.where(rq1["team"] == team, team, "Other teams") \
                if team != "All teams" else "Home game"
            fig = px.scatter(rq1, x="toxic_share", y="attendance_dev", color="highlight",
                             hover_data={"team": True, "opponent": True, "week": True,
                                         "kickoff": "|%b %d", "posts": ":,", "attendance": ":,",
                                         "highlight": False},
                             labels={"toxic_share": "Toxic posts about home team, 7 days before kickoff (%)",
                                     "attendance_dev": "Attendance vs. team average", "highlight": ""})
            fig.add_hline(y=0, line_dash="dot", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Attendance is measured in {method}. Only home games with all 7 prior days "
                       f"classified (≥ {MIN_COVERED_DAY:,} posts/day) on {' and '.join(platforms)} are "
                       f"included; neutral-site games and teams with fewer than 2 such games are left out. "
                       f"Skipped: {skipped['missing days']} games for missing days, "
                       f"{skipped['too few posts']} for too few posts.")
            with st.expander("Show the games"):
                st.dataframe(rq1.drop(columns="highlight")
                                .round({"toxic_share": 2, "attendance_dev": 2, "pct_capacity": 2}),
                             hide_index=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    if games is None:
        st.info(f"Add {GAMES_CSV} (team, opponent, home, result, kickoff, end_time) "
                "from the ESPN data to enable this view.")
    else:
        shares = post_game_shares(team_posts, games)
        if not shares.empty:
            shares = shares[shares["platform"].isin(platforms)
                            & shares["kickoff"].dt.tz_convert(TZ).dt.tz_localize(None)
                                .between(start, end + pd.Timedelta(days=1))]
            if team != "All teams":
                shares = shares[shares["team"] == team]
        if shares.empty:
            st.info("No team-games with enough posts for this selection.")
        else:
            shares["result"] = shares["result"].map({"W": "Win", "L": "Loss"})
            fig = px.box(shares, x="result", y="toxic_share", color="platform", points="all",
                         color_discrete_map=COLORS, category_orders={"result": ["Win", "Loss"]},
                         hover_data=["team", "opponent", "posts"],
                         labels={"result": "", "toxic_share": "Toxic posts in 24h after game (%)",
                                 "platform": ""})
            st.plotly_chart(fig, use_container_width=True)

            summary = (shares.groupby(["platform", "result"])["toxic_share"]
                             .agg(team_games="size", mean="mean", median="median")
                             .round(2).reset_index())
            st.dataframe(summary, hide_index=True)

            for p in platforms:
                s = shares[shares["platform"] == p]
                L, W = s.loc[s.result == "Loss", "toxic_share"], s.loc[s.result == "Win", "toxic_share"]
                if len(L) >= 3 and len(W) >= 3:
                    _, pval = mannwhitneyu(L, W, alternative="two-sided")
                    st.write(f"**{p}:** loss − win = {L.mean() - W.mean():+.2f} pts, "
                             f"Mann-Whitney U p = {pval:.3f}")

            st.markdown("**Is the rise larger on one platform?**")
            grp = {(p, r): shares.loc[(shares.platform == p) & (shares.result == r), "toxic_share"].to_numpy()
                   for p in PLATFORMS for r in ["Loss", "Win"]}
            if set(PLATFORMS) <= set(platforms) and all(len(v) >= 3 for v in grp.values()):
                obs, lo, hi = bootstrap_diff(grp[("YouTube", "Loss")], grp[("YouTube", "Win")],
                                             grp[("Bluesky", "Loss")], grp[("Bluesky", "Win")])
                bigger = "YouTube" if obs > 0 else "Bluesky"
                st.write(f"(YouTube loss − win) − (Bluesky loss − win) = **{obs:+.2f} pts**, "
                         f"95% bootstrap CI: **{lo:+.2f} to {hi:+.2f}** ({BOOTSTRAP_N:,} resamples).")
                if lo > 0 or hi < 0:
                    st.write(f"The interval excludes zero: the rise after losses is significantly larger on **{bigger}**.")
                else:
                    st.write("The interval includes zero: no significant difference between the platforms.")
            else:
                st.caption("Needs both platforms selected and at least 3 wins and 3 losses on each.")

# ---------------------------------------------------------------- most targeted
with tab_top:
    rank_by = st.radio("Rank by", ["Toxic share (%)", "Number of toxic posts"], horizontal=True,
                       key="rank_by")
    col = "toxic_share" if rank_by.startswith("Toxic share") else "toxic_posts"
    top_n = st.slider("How many to show", 5, 32, 15)
    labels = {"toxic_share": "Toxic share (%)", "toxic_posts": "Toxic posts", "posts": "Posts"}

    def bar(t, key, title):
        t = t.sort_values(col, ascending=False).head(top_n)
        fig = px.bar(t, x=col, y=key, orientation="h", color="platform" if "platform" in t else None,
                     color_discrete_map=COLORS, title=title,
                     hover_data={"posts": ":,", "toxic_posts": ":,", "toxic_share": ":.1f"},
                     labels={**labels, key: ""})
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=max(350, 28 * len(t)))
        st.plotly_chart(fig, use_container_width=True)

    # Teams (ignores the team filter so every team is ranked)
    st.subheader("Teams receiving the most toxicity")
    team_view = team_posts[team_posts["platform"].isin(platforms) & team_posts["day"].between(start, end)]
    teams_t = leaderboard(team_view, "team", MIN_TEAM_POSTS)
    if teams_t.empty:
        st.info(f"No team has {MIN_TEAM_POSTS}+ posts for this selection.")
    else:
        bar(teams_t, "team", f"Top {min(top_n, len(teams_t))} teams · {label}")
        st.caption(f"Teams with fewer than {MIN_TEAM_POSTS:,} posts are left out. "
                   "Posts that mention several teams count toward each one.")

    # Players (respects the team filter: pick a team to see its players)
    st.subheader("Players receiving the most toxicity" + ("" if team == "All teams" else f" · {team} posts"))
    pv = view.dropna(subset=["players"])
    pv = pv[pv["players"].astype(str).str.len() > 0]
    if pv.empty:
        st.info("No player names found for this selection. Player names come from the "
                "`players` column; Bluesky files may not have one.")
    else:
        pv = pv.assign(player=pv["players"].astype(str).str.split("|")).explode("player")
        pv["player"] = pv["player"].str.strip()
        players_t = leaderboard(pv[pv["player"] != ""], "player", MIN_PLAYER_POSTS)
        if players_t.empty:
            st.info(f"No player has {MIN_PLAYER_POSTS}+ mentions for this selection.")
        else:
            bar(players_t, "player", f"Top {min(top_n, len(players_t))} players · {label}")
            covered = sorted(pv["platform"].unique())
            st.caption(f"Players with fewer than {MIN_PLAYER_POSTS} mentions are left out. "
                       f"Player names available from: {', '.join(covered)}.")

    # Side-by-side by platform when both are picked
    if len(platforms) > 1 and not teams_t.empty:
        with st.expander("Compare teams by platform"):
            by_p = pd.concat([leaderboard(team_view[team_view.platform == p], "team", MIN_TEAM_POSTS)
                              .assign(platform=p) for p in platforms])
            keep = teams_t.sort_values(col, ascending=False).head(top_n)["team"]
            by_p = by_p[by_p["team"].isin(keep)]
            fig = px.bar(by_p, x=col, y="team", color="platform", barmode="group", orientation="h",
                         color_discrete_map=COLORS, labels={**labels, "team": "", "platform": ""},
                         hover_data={"posts": ":,", "toxic_posts": ":,", "toxic_share": ":.1f"})
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=max(350, 40 * len(keep)))
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    vol = view.groupby(["day", "platform"]).size().reset_index(name="posts")
    fig = px.bar(vol, x="day", y="posts", color="platform", barmode="group",
                 color_discrete_map=COLORS, labels={"day": "", "posts": "Posts", "platform": ""})
    fig.update_layout(legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
