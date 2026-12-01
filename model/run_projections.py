"""Daily NFL prop projections. Runs in GitHub Actions; writes data/projections.json for the website.

Model (backtested in the research notebook, see README):
  team volume:  expected team pass attempts / carries = linear model of the team's recent volume, the opponent's
                volume allowed, the team's spread and the game total
  player share: decayed share of team targets / carries / pass attempts, shrunk toward the position average
  efficiency:   decayed catch rate, yards per target / carry / attempt, shrunk toward the position average
  QB out:       if a regular QB is ruled Out or Doubtful, the next QB inherits his attempt share
Decay: each game back counts 0.75 as much; last season counts 0.25 as much on top.

Usage:
  python model/run_projections.py                      # upcoming games -> data/projections.json
  python model/run_projections.py --replay 2026 11     # projections for 2026 week 11 using only earlier games (QA)
"""
import argparse, datetime as dt, gzip, io, json, os, sys, unicodedata, re
import numpy as np, pandas as pd, requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARAMS = json.load(open(os.path.join(HERE, 'params.json')))
REL = 'https://github.com/nflverse/nflverse-data/releases/download'
GAMES_URL = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'
ESPN = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={}'
ESPN_TO_NFLVERSE = {'WSH': 'WAS', 'LAR': 'LA', 'JAX': 'JAX'}
SKILL = ['QB', 'RB', 'FB', 'WR', 'TE']
STATS = ['attempts', 'completions', 'passing_yards', 'carries', 'rushing_yards', 'targets', 'receptions', 'receiving_yards']
MARKETS = ['receptions', 'rec_yds', 'rush_att', 'rush_yds', 'pass_att', 'pass_yds']
MU_COL = dict(receptions='receptions_mu', rec_yds='rec_yds_mu', rush_att='carries_mu', rush_yds='rush_yds_mu',
              pass_att='pass_att_mu', pass_yds='pass_yds_mu')
CACHE = os.environ.get('NFL_CACHE', os.path.join(ROOT, '.cache'))


def _valid(path):
    """True if the file looks complete: parquet has PAR1 at both ends; csv is non-empty and not an HTML error page."""
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as fh:
            head = fh.read(4)
            if path.endswith('.parquet'):
                fh.seek(max(size - 4, 0)); return size > 8 and head == b'PAR1' and fh.read(4) == b'PAR1'
            return size > 100 and not head.lstrip().startswith(b'<')
    except OSError:
        return False


def get(url, name, tries=4):
    """Download to the cache with validation and retries. If every try fails, fall back to the last good cached copy."""
    import time
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, name)
    if os.environ.get('NFL_OFFLINE') or os.environ.get('NFL_REFRESH') == '0':
        if _valid(p): return p
    tmp = p + '.part'
    for i in range(tries):
        try:
            r = requests.get(url, timeout=180)
            if r.ok:
                open(tmp, 'wb').write(r.content)
                if _valid(tmp):
                    os.replace(tmp, p); return p
            print(f'download {name}: try {i + 1} got HTTP {r.status_code}, {len(r.content)} bytes', file=sys.stderr)
        except requests.RequestException as e:
            print(f'download {name}: try {i + 1} failed: {e}', file=sys.stderr)
        time.sleep(5 * (i + 1))
    if _valid(p):
        print(f'download {name}: using last good cached copy', file=sys.stderr); return p
    raise RuntimeError(f'could not download {name} and no cached copy')


def load(season):
    yrs = [season - 1, season]
    stats = pd.concat([pd.read_parquet(get(f'{REL}/stats_player/stats_player_week_{y}.parquet', f'stats_{y}.parquet')) for y in yrs])
    snaps = pd.concat([pd.read_parquet(get(f'{REL}/snap_counts/snap_counts_{y}.parquet', f'snaps_{y}.parquet')) for y in yrs])
    players = pd.read_parquet(get(f'{REL}/players/players.parquet', 'players.parquet'))
    try:
        inj = pd.read_parquet(get(f'{REL}/injuries/injuries_{season}.parquet', f'injuries_{season}.parquet'))
    except Exception as e:  # injuries file can lag at season start
        print('injuries unavailable:', e, file=sys.stderr); inj = pd.DataFrame(columns=['season', 'week', 'team', 'gsis_id', 'report_status'])
    games = pd.read_csv(get(GAMES_URL, 'games.csv'), low_memory=False)
    return stats, snaps, players, inj, games[games.season.isin(yrs)]


def player_games(stats, snaps, players, games):
    """One row per skill player per game played (offense snaps > 0 or any recorded stat)."""
    stats = stats[stats.season_type.isin(['REG', 'POST'])]
    snaps = snaps[(snaps.offense_snaps > 0) & snaps.position.isin(SKILL)].copy()
    pmap = players.dropna(subset=['pfr_id']).drop_duplicates('pfr_id').set_index('pfr_id').gsis_id
    snaps['player_id'] = snaps.pfr_player_id.map(pmap)
    snaps = snaps.dropna(subset=['player_id'])[['game_id', 'player_id', 'team']]
    st = stats[['player_id', 'player_display_name', 'position', 'game_id', 'team'] + STATS].copy()
    team = st.groupby(['game_id', 'team']).agg(team_pass_att=('attempts', 'sum'), team_carries=('carries', 'sum')).reset_index()
    df = snaps.merge(st, on=['game_id', 'player_id'], how='outer', suffixes=('_snap', ''))
    df['team'] = df.team.fillna(df.team_snap)
    pl = players.drop_duplicates('gsis_id').set_index('gsis_id')
    ident = st.drop_duplicates('player_id').set_index('player_id')
    df['player_display_name'] = df.player_display_name.fillna(df.player_id.map(ident.player_display_name)).fillna(df.player_id.map(pl.display_name))
    df['position'] = df.position.fillna(df.player_id.map(ident.position)).fillna(df.player_id.map(pl.position))
    df = df[df.position.isin(SKILL)]
    df[STATS] = df[STATS].fillna(0.0)
    g = games[['game_id', 'season', 'week', 'gameday', 'gametime', 'away_team', 'home_team', 'spread_line', 'total_line']]
    df = df.drop(columns=['team_snap']).merge(g, on='game_id', how='inner')
    df = df.merge(team, on=['game_id', 'team'], how='left')
    return df


def add_context(df):
    df['home'] = (df.team == df.home_team).astype(int)
    df['opp'] = np.where(df.home == 1, df.away_team, df.home_team)
    df['team_spread'] = np.where(df.home == 1, df.spread_line, -df.spread_line)  # + = team favored
    opp = df.drop_duplicates(['game_id', 'team'])[['game_id', 'team', 'team_pass_att', 'team_carries']].rename(
        columns={'team': 'opp', 'team_pass_att': 'opp_pass_att', 'team_carries': 'opp_carries'})
    return df.drop(columns=[c for c in ['opp_pass_att', 'opp_carries'] if c in df]).merge(opp, on=['game_id', 'opp'], how='left')


def decayed(df, group, cols, a, b):
    """Decayed sums over PRIOR rows in each group (rows must be in time order)."""
    out = {c: np.zeros(len(df)) for c in cols}
    vals = {c: df[c].values.astype(float) for c in cols}
    seasons = df.season.values
    for _, idx in df.groupby(group).indices.items():
        S = dict.fromkeys(cols, 0.0); prev = None
        for i in idx:
            if prev is not None and seasons[i] != prev:
                for c in cols: S[c] *= b
            for c in cols: out[c][i] = S[c]
            for c in cols: S[c] = a * S[c] + (0.0 if np.isnan(vals[c][i]) else vals[c][i])
            prev = seasons[i]
    return out


def features(df):
    P = PARAMS['P']; a, b, ta = P['a'], P['b'], P['team_a']
    df = df.sort_values(['gameday', 'gametime', 'game_id', 'player_id']).reset_index(drop=True)
    tg = df.drop_duplicates(['game_id', 'team'])[['game_id', 'team', 'opp', 'season', 'gameday', 'gametime',
                                                   'team_pass_att', 'team_carries', 'opp_pass_att', 'opp_carries']].reset_index(drop=True)
    tg['one'] = 1.0
    t = decayed(tg, 'team', ['team_pass_att', 'team_carries', 'opp_pass_att', 'opp_carries', 'one'], ta, b)
    n = np.where(t['one'] > 0, t['one'], np.nan)
    tg['T_pass'] = t['team_pass_att'] / n; tg['T_rush'] = t['team_carries'] / n
    tg['D_pass'] = t['opp_pass_att'] / n; tg['D_rush'] = t['opp_carries'] / n
    df = df.merge(tg[['game_id', 'team', 'T_pass', 'T_rush']], on=['game_id', 'team'], how='left')
    df = df.merge(tg[['game_id', 'team', 'D_pass', 'D_rush']].rename(columns={'team': 'opp'}), on=['game_id', 'opp'], how='left')
    df = df.sort_values(['gameday', 'gametime', 'game_id', 'player_id']).reset_index(drop=True)
    df['one'] = 1.0
    cols = STATS + ['team_pass_att', 'team_carries']
    s = decayed(df, 'player_id', cols + ['one'], a, b)
    for c in cols: df['S_' + c] = s[c]
    df['P_n'] = s['one']
    df['P_cnt'] = df.groupby('player_id').cumcount()
    return df


def project(df):
    P = PARAMS['P']; pr = PARAMS['priors']; vol = PARAMS['vol']
    pos = df.position.replace({'FB': 'RB'})
    g = lambda k: pos.map(lambda p: pr[p][k]).values
    TPA, TCA, m = 34.0, 26.0, P['m_share']
    tgt = (df.S_targets + m * g('tgt') * TPA) / (df.S_team_pass_att + m * TPA)
    car = (df.S_carries + m * g('car') * TCA) / (df.S_team_carries + m * TCA)
    att = (df.S_attempts + m * g('att') * TPA) / (df.S_team_pass_att + m * TPA)
    catch = (df.S_receptions + P['k_tgt'] * g('cr')) / (df.S_targets + P['k_tgt'])
    ypt = (df.S_receiving_yards + P['k_tgt'] * g('ypt')) / (df.S_targets + P['k_tgt'])
    ypc = (df.S_rushing_yards + P['k_car'] * g('ypc')) / (df.S_carries + P['k_car'])
    ypa = (df.S_passing_yards + P['k_att'] * g('ypa')) / (df.S_attempts + P['k_att'])
    X = np.column_stack([np.ones(len(df)), df.T_pass, df.D_pass, df.T_rush, df.D_rush, df.team_spread, df.total_line])
    df['team_pass_mu'] = X @ np.array(vol['pass']); df['team_rush_mu'] = X @ np.array(vol['rush'])
    df['att_share'] = att
    df['targets_mu'] = tgt * df.team_pass_mu
    df['receptions_mu'] = df.targets_mu * catch
    df['rec_yds_mu'] = df.targets_mu * ypt
    df['carries_mu'] = car * df.team_rush_mu
    df['rush_yds_mu'] = df.carries_mu * ypc
    df['pass_att_mu'] = att * df.team_pass_mu
    df['pass_yds_mu'] = df.pass_att_mu * ypa
    return df


def qb_out_multiplier(df, absent_att_share):
    """absent_att_share: dict (game_id, team) -> summed raw decayed attempt share of regular QBs ruled out.
    The present player with the biggest attempt share inherits it (multiplier capped)."""
    cap = PARAMS['qb_out']['max_multiplier']
    df['qb_mult'] = 1.0
    for (gid, team), A in absent_att_share.items():
        sel = (df.game_id == gid) & (df.team == team)
        if not sel.any() or A <= 0: continue
        i = df.loc[sel, 'att_share'].idxmax()
        df.loc[i, 'qb_mult'] = min(cap, max(1.0, A / max(df.loc[i, 'att_share'], 1e-6)))
    df['pass_att_mu'] *= df.qb_mult; df['pass_yds_mu'] *= df.qb_mult
    return df


def raw_att_share_after(df):
    """Each player's raw decayed attempt share including the game in his row (last known role)."""
    a = PARAMS['P']['a']
    return (a * df.S_attempts + df.attempts) / (a * df.S_team_pass_att + df.team_pass_att).clip(lower=1)


def espn_lines(dates):
    """(home, away) -> (home spread as team margin, total) from ESPN/DraftKings. Spread here: + = home favored."""
    out = {}
    for d in sorted(set(dates)):
        try:
            j = requests.get(ESPN.format(d.replace('-', '')), timeout=30).json()
        except Exception as e:
            print('espn', d, e, file=sys.stderr); continue
        for ev in j.get('events', []):
            c = ev['competitions'][0]
            teams = {x['homeAway']: ESPN_TO_NFLVERSE.get(x['team']['abbreviation'], x['team']['abbreviation']) for x in c['competitors']}
            odds = (c.get('odds') or [{}])[0]
            total = odds.get('overUnder'); det = odds.get('details') or ''
            m = re.match(r'([A-Z]+)\s+(-?\d+(?:\.\d+)?)', det)
            spread = None
            if det.upper().startswith('EVEN'):
                spread = 0.0
            elif m:
                fav = ESPN_TO_NFLVERSE.get(m.group(1), m.group(1)); pts = abs(float(m.group(2)))
                spread = pts if fav == teams.get('home') else -pts
            out[(teams.get('home'), teams.get('away'))] = (spread, total)
    return out


def norm_name(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r"[.'’]", '', s); s = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def build_upcoming(pg, inj, games, today):
    """Synthetic rows for each team's next unplayed game: players seen in the team's last 3 games, minus Out/Doubtful."""
    sched = games[(games.home_score.isna()) & (pd.to_datetime(games.gameday) >= pd.Timestamp(today))].copy()
    sched = sched.sort_values(['gameday', 'gametime'])
    nxt = {}
    for _, gm in sched.iterrows():
        for t in (gm.home_team, gm.away_team):
            nxt.setdefault(t, gm)
    lines = espn_lines([g.gameday for g in nxt.values()])
    rows, absent_qb, status_of = [], {}, {}
    last_inj = inj.sort_values('week').groupby(['team', 'gsis_id']).tail(1) if len(inj) else inj
    pg = features(pg)
    pg['att_after'] = raw_att_share_after(pg)
    tg_order = pg.drop_duplicates(['game_id', 'team']).sort_values(['gameday', 'gametime'])
    for team, gm in nxt.items():
        recent = tg_order[tg_order.team == team].tail(3).game_id
        cand = pg[pg.game_id.isin(recent) & (pg.team == team)].sort_values('gameday').groupby('player_id').tail(1)
        wk_inj = last_inj[(last_inj.team == team) & (last_inj.week == gm.week)] if len(last_inj) else last_inj
        st = dict(zip(wk_inj.gsis_id, wk_inj.report_status)) if len(wk_inj) else {}
        spread, total = lines.get((gm.home_team, gm.away_team), (None, None))
        if spread is None and pd.notna(gm.spread_line): spread = float(gm.spread_line)
        if total is None and pd.notna(gm.total_line): total = float(gm.total_line)
        for _, r in cand.iterrows():
            s = st.get(r.player_id)
            if s in ('Out', 'Doubtful'):
                if r.att_after >= PARAMS['qb_out']['regular_att_share_min']:
                    absent_qb[(gm.game_id, team)] = absent_qb.get((gm.game_id, team), 0.0) + r.att_after
                continue
            status_of[(gm.game_id, r.player_id)] = s
            rows.append(dict(player_id=r.player_id, player_display_name=r.player_display_name, position=r.position,
                             game_id=gm.game_id, team=team, season=gm.season, week=gm.week, gameday=gm.gameday,
                             gametime=gm.gametime, away_team=gm.away_team, home_team=gm.home_team,
                             spread_line=spread if spread is not None else np.nan, total_line=total if total is not None else np.nan,
                             upcoming=True, **{c: 0.0 for c in STATS}, team_pass_att=np.nan, team_carries=np.nan))
    return pd.DataFrame(rows), absent_qb, status_of, lines


def market_block(r):
    E = PARAMS['eligibility']; out = {}
    c = {k: PARAMS['markets'][k]['dist'][0] for k in MARKETS}
    if r.targets_mu >= E['receiving']['targets_mean_min']:
        out['receptions'] = c['receptions'] * r.receptions_mu; out['rec_yds'] = c['rec_yds'] * r.rec_yds_mu
    if r.carries_mu >= E['rushing']['carries_mean_min']:
        out['rush_att'] = c['rush_att'] * r.carries_mu; out['rush_yds'] = c['rush_yds'] * r.rush_yds_mu
    if r.pass_att_mu >= E['passing']['pass_att_mean_min']:
        out['pass_att'] = c['pass_att'] * r.pass_att_mu; out['pass_yds'] = c['pass_yds'] * r.pass_yds_mu
    return {k: round(float(v), 3) for k, v in out.items()}


def run(today, out_path):
    season = today.year if today.month >= 8 else today.year - 1
    stats, snaps, players, inj, games = load(season)
    pg = add_context(player_games(stats, snaps, players, games))
    up, absent_qb, status_of, lines = build_upcoming(pg, inj, games[games.season == season], today)
    if up.empty:
        json.dump(dict(generated_at=dt.datetime.utcnow().isoformat() + 'Z', season=season, players=[], games=[],
                       note='No upcoming games found.'), open(out_path, 'w')); return
    allr = add_context(pd.concat([pg.drop(columns=['opp_pass_att', 'opp_carries', 'home', 'opp', 'team_spread'], errors='ignore'), up], ignore_index=True))
    allr['upcoming'] = allr.upcoming.fillna(False).astype(bool)
    allr['no_line'] = allr.upcoming & (allr.team_spread.isna() | allr.total_line.isna())
    med_total = float(games[games.season == season].total_line.median())
    allr.loc[allr.upcoming & allr.team_spread.isna(), 'team_spread'] = 0.0
    allr.loc[allr.upcoming & allr.total_line.isna(), 'total_line'] = med_total
    f = project(features(allr))
    f = qb_out_multiplier(f, absent_qb)
    u = f[f.upcoming].copy()
    plist = []
    for _, r in u.iterrows():
        mk = market_block(r)
        if not mk or r.P_cnt < 3: continue
        flags = []
        if r.qb_mult > 1: flags.append('qb_out_boost')
        if r.no_line: flags.append('no_game_line')
        plist.append(dict(player_id=r.player_id, name=r.player_display_name, position=r.position, team=r.team, opp=r.opp,
                          home=bool(r.home), game_id=r.game_id, gameday=r.gameday, gametime=r.gametime,
                          status=status_of.get((r.game_id, r.player_id)), name_key=norm_name(r.player_display_name),
                          team_pass_att=round(float(r.team_pass_mu), 2), team_carries=round(float(r.team_rush_mu), 2),
                          targets=round(float(r.targets_mu), 2), qb_multiplier=round(float(r.qb_mult), 3),
                          means=mk, flags=flags))
    glist = []
    for gid, q in u.groupby('game_id'):
        h = q[q.home == 1].iloc[0] if (q.home == 1).any() else q.iloc[0]
        glist.append(dict(game_id=gid, gameday=h.gameday, gametime=h.gametime, home=h.home_team, away=h.away_team,
                          home_spread=None if pd.isna(h.spread_line) else float(h.spread_line),
                          total=None if pd.isna(h.total_line) else float(h.total_line)))
    model = {k: dict(family=v['family'], dist=v['dist'], recal=v['recal'], clamp=PARAMS['clamp'][k]) for k, v in PARAMS['markets'].items()}
    out = dict(generated_at=dt.datetime.utcnow().replace(microsecond=0).isoformat() + 'Z', season=season,
               data_through=str(pg.gameday.max()), model=model, games=sorted(glist, key=lambda g: (g['gameday'], g['gametime'] or '')),
               players=sorted(plist, key=lambda p: (p['gameday'], p['team'], p['position'], p['name'])))
    json.dump(out, open(out_path, 'w'), indent=1)
    print(f"wrote {len(plist)} players, {len(glist)} games -> {out_path}", file=sys.stderr)


def replay(season, week):
    """Projections for players who actually played in (season, week), using only earlier games. For QA."""
    stats, snaps, players, inj, games = load(season)
    pg = add_context(player_games(stats, snaps, players, games))
    pg['upcoming'] = (pg.season == season) & (pg.week == week)
    pg = pg[~((pg.season == season) & (pg.week > week))]
    f = project(features(pg))
    # QB out: regular QBs who played the team's previous games but not this one
    tg = f.drop_duplicates(['game_id', 'team']).sort_values(['gameday', 'gametime'])
    f['att_after'] = raw_att_share_after(f)
    absent = {}
    for (gid, team), q in f[f.upcoming].groupby(['game_id', 'team']):
        prev = tg[(tg.team == team) & (tg.gameday < q.gameday.iloc[0])].tail(3).game_id
        h = f[f.game_id.isin(prev) & (f.team == team)]
        apps = h.groupby('player_id').size()
        lastrole = h.sort_values('gameday').groupby('player_id').tail(1).set_index('player_id')
        lastrole = lastrole[apps.reindex(lastrole.index) >= min(2, len(prev))]
        gone = lastrole[~lastrole.index.isin(q.player_id) & (lastrole.att_after >= PARAMS['qb_out']['regular_att_share_min'])]
        if len(gone): absent[(gid, team)] = float(gone.att_after.sum())
    f = qb_out_multiplier(f, absent)
    return f[f.upcoming & (f.P_cnt >= 3)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', nargs=2, type=int)
    ap.add_argument('--today')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'projections.json'))
    a = ap.parse_args()
    if a.replay:
        r = replay(*a.replay)
        cols = ['player_display_name', 'team', 'position', 'receptions_mu', 'rec_yds_mu', 'carries_mu', 'rush_yds_mu', 'pass_att_mu', 'pass_yds_mu']
        print(r[cols].round(2).to_string())
    else:
        run(dt.date.fromisoformat(a.today) if a.today else dt.date.today(), a.out)
