"""Player-game table for NFL props: one row per offensive skill player who took an offensive snap.
Sources: nflverse weekly player stats, snap counts, players id map, nfldata games (spread/total)."""
import pandas as pd, numpy as np, sys
R = 'raw'
YEARS = range(2021, 2027)

stats = pd.concat([pd.read_parquet(f'{R}/stats_player_week_{y}.parquet') for y in YEARS])
stats = stats[stats.season_type.isin(['REG', 'POST'])]
snaps = pd.concat([pd.read_parquet(f'{R}/snap_counts_{y}.parquet') for y in YEARS])
players = pd.read_parquet(f'{R}/players.parquet')[['gsis_id', 'pfr_id', 'display_name', 'position']]
games = pd.read_csv(f'{R}/games.csv', low_memory=False)
games = games[games.season.isin(YEARS)]

# ---- participation from snap counts (offense snaps > 0), skill positions only
snaps = snaps[(snaps.offense_snaps > 0) & snaps.position.isin(['QB', 'RB', 'FB', 'WR', 'TE'])]
pmap = players.dropna(subset=['pfr_id']).drop_duplicates('pfr_id').set_index('pfr_id').gsis_id
snaps['player_id'] = snaps.pfr_player_id.map(pmap)
print('snap rows', len(snaps), 'unmapped', snaps.player_id.isna().sum(), file=sys.stderr)
snaps = snaps.dropna(subset=['player_id'])[['game_id', 'player_id', 'team', 'offense_snaps', 'offense_pct']]

cols = ['player_id', 'player_display_name', 'position', 'season', 'week', 'season_type', 'game_id', 'team',
        'opponent_team', 'attempts', 'completions', 'passing_yards', 'sacks_suffered', 'carries', 'rushing_yards',
        'targets', 'receptions', 'receiving_yards', 'receiving_air_yards']
st = stats[cols].copy()
# team totals from ALL players (includes non-skill trick plays)
team = st.groupby(['game_id', 'team']).agg(team_pass_att=('attempts', 'sum'), team_carries=('carries', 'sum'),
                                          team_targets=('targets', 'sum'), team_sacks=('sacks_suffered', 'sum')).reset_index()

df = snaps.merge(st, on=['game_id', 'player_id'], how='outer', suffixes=('_snap', ''))
df['team'] = df.team.fillna(df.team_snap)
# fill identity for snap-only rows (played, recorded no stats)
ident = st.drop_duplicates('player_id').set_index('player_id')[['player_display_name', 'position']]
pl = players.drop_duplicates('gsis_id').set_index('gsis_id')
df['player_display_name'] = df.player_display_name.fillna(df.player_id.map(ident.player_display_name)).fillna(df.player_id.map(pl.display_name))
df['position'] = df.position.fillna(df.player_id.map(ident.position)).fillna(df.player_id.map(pl.position))
df = df[df.position.isin(['QB', 'RB', 'FB', 'WR', 'TE'])]
for c in ['attempts', 'completions', 'passing_yards', 'sacks_suffered', 'carries', 'rushing_yards', 'targets', 'receptions', 'receiving_yards', 'receiving_air_yards']:
    df[c] = df[c].fillna(0.0)

g = games[['game_id', 'season', 'game_type', 'week', 'gameday', 'gametime', 'away_team', 'home_team', 'spread_line', 'total_line',
           'roof', 'wind', 'temp', 'home_score', 'away_score']]
df = df.drop(columns=['season', 'week', 'season_type', 'opponent_team', 'team_snap']).merge(g, on='game_id', how='inner')
df['home'] = (df.team == df.home_team).astype(int)
df['opp'] = np.where(df.home == 1, df.away_team, df.home_team)
# nflverse spread_line: positive = home team favored. Team's expected margin:
df['team_spread'] = np.where(df.home == 1, df.spread_line, -df.spread_line)
df['implied_total'] = df.total_line / 2 + df.team_spread / 2
df = df.merge(team, on=['game_id', 'team'], how='left')
opp_team = team.rename(columns={'team': 'opp', 'team_pass_att': 'opp_pass_att', 'team_carries': 'opp_carries',
                                'team_targets': 'opp_targets', 'team_sacks': 'opp_sacks'})
df = df.merge(opp_team, on=['game_id', 'opp'], how='left')
df['offense_snaps'] = df.offense_snaps.fillna(np.nan)
df = df.sort_values(['gameday', 'gametime', 'game_id', 'team', 'player_id']).reset_index(drop=True)
df.to_parquet('pg.parquet')
print(df.shape, file=sys.stderr)
print(df.groupby('season').agg(rows=('player_id', 'size'), games=('game_id', 'nunique'),
                               snap_missing=('offense_snaps', lambda v: v.isna().mean())).round(3))
print(df[df.season == 2026].week.max())
print(df[(df.player_display_name.str.contains('Puka|Bijan', na=False)) & (df.season == 2026)][
    ['week', 'player_display_name', 'team', 'opp', 'offense_pct', 'targets', 'receptions', 'receiving_yards', 'carries', 'rushing_yards', 'team_pass_att', 'team_spread', 'total_line']].tail(6).to_string())
