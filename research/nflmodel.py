"""NFL prop projection model: opportunity x efficiency, walk-forward.

Decayed sums: for a series x over a player's (or team's) prior games,
  S = sum_i w_i * x_i, w_i = a^(games ago - 1) * b^(seasons ago)
Shrunk rate = (S_num + m * prior * D) / (S_den + m * D), i.e. m pseudo-games at the position prior.
"""
import numpy as np, pandas as pd

PG = 'pg.parquet'


def decayed(groups, keys, cols, a, b, seasons, use=None):
    """For each row, decayed sums of cols over PRIOR rows in the same group (ordered). Returns dict col->array, plus 'n'."""
    N = len(next(iter(keys.values())))
    out = {c: np.zeros(N) for c in cols + ["n", "cnt"]}
    for _, idx in groups:
        S = {c: 0.0 for c in cols + ['n', 'cnt']}
        prev_season = None
        for i in idx:
            s = seasons[i]
            if prev_season is not None and s != prev_season:
                for c in cols + ['n']: S[c] *= b
            for c in S: out[c][i] = S[c]
            if use is not None and not use[i]:
                prev_season = s
                continue
            for c in cols: S[c] = a * S[c] + keys[c][i]
            S['n'] = a * S['n'] + 1.0
            S['cnt'] += 1.0
            prev_season = s
    return out


def build_features(df, P):
    a, b = P['a'], P['b']
    df = df.reset_index(drop=True)
    seasons = df.season.values
    # ---------- team level (one row per team-game)
    tg = df.drop_duplicates(['game_id', 'team'])[['game_id', 'team', 'opp', 'season', 'gameday', 'gametime',
                                                   'team_pass_att', 'team_carries', 'opp_pass_att', 'opp_carries']].copy()
    tg = tg.sort_values(['gameday', 'gametime', 'game_id']).reset_index(drop=True)
    vals = {c: tg[c].values.astype(float) for c in ['team_pass_att', 'team_carries', 'opp_pass_att', 'opp_carries']}
    ta = P['team_a']
    tf = decayed(tg.groupby('team').indices.items(), vals, ['team_pass_att', 'team_carries'], ta, b, tg.season.values)
    # defense: attempts FACED by this team's defense = opponent's attempts in games this team played
    df_ = decayed(tg.groupby('team').indices.items(), vals, ['opp_pass_att', 'opp_carries'], ta, b, tg.season.values)
    n = np.maximum(tf['n'], 1e-9)
    tg['T_pass'] = np.where(tf['n'] > 0, tf['team_pass_att'] / n, np.nan)
    tg['T_rush'] = np.where(tf['n'] > 0, tf['team_carries'] / n, np.nan)
    tg['D_pass'] = np.where(df_['n'] > 0, df_['opp_pass_att'] / np.maximum(df_['n'], 1e-9), np.nan)
    tg['D_rush'] = np.where(df_['n'] > 0, df_['opp_carries'] / np.maximum(df_['n'], 1e-9), np.nan)
    tg['T_n'] = tf['n']
    # attach own and opponent's team features
    own = tg[['game_id', 'team', 'T_pass', 'T_rush', 'T_n']]
    opp = tg[['game_id', 'team', 'D_pass', 'D_rush']].rename(columns={'team': 'opp'})
    df = df.merge(own, on=['game_id', 'team'], how='left').merge(opp, on=['game_id', 'opp'], how='left')

    # ---------- player level
    df = df.sort_values(['gameday', 'gametime', 'game_id', 'player_id']).reset_index(drop=True)
    keys = {c: df[c].values.astype(float) for c in ['targets', 'receptions', 'receiving_yards', 'carries', 'rushing_yards',
                                                     'attempts', 'passing_yards', 'team_pass_att', 'team_carries']}
    has = (df[['targets', 'carries', 'attempts', 'receptions']].sum(axis=1) > 0).values
    df['has_stats'] = has
    pf = decayed(df.groupby("player_id").indices.items(), keys, list(keys), a, b, df.season.values)
    for c in keys: df['S_' + c] = pf[c]
    df['P_n'] = pf['n']
    df['P_cnt'] = pf['cnt']
    return df


POS_PRIOR = {  # position priors (set from 2021 data in fit_priors)
}


def fit_priors(df):
    """Position-level rates from 2021 (prop-relevant players: >=40% snaps)."""
    d = df[(df.season == 2021) & (df.offense_pct >= 0.4)]
    pr = {}
    for pos, q in d.groupby(d.position.replace({'FB': 'RB'})):
        pr[pos] = dict(tgt=q.targets.sum() / q.team_pass_att.sum(), car=q.carries.sum() / q.team_carries.sum(),
                       att=q.attempts.sum() / q.team_pass_att.sum(), cr=q.receptions.sum() / max(q.targets.sum(), 1),
                       ypt=q.receiving_yards.sum() / max(q.targets.sum(), 1), ypc=q.rushing_yards.sum() / max(q.carries.sum(), 1),
                       ypa=q.passing_yards.sum() / max(q.attempts.sum(), 1))
    return pr


def project(df, P, pr, vol):
    """Mean projections for the six markets. vol: fitted volume regression coefficients."""
    pos = df.position.replace({'FB': 'RB'})
    g = lambda k: pos.map(lambda p: pr[p][k]).values
    TPA, TCA = 34.0, 26.0  # typical team pass attempts / carries per game (pseudo-game denominators)
    m_share, m_eff = P['m_share'], P['m_eff']
    tgt_rate = (df.S_targets + m_share * g('tgt') * TPA) / (df.S_team_pass_att + m_share * TPA)
    car_rate = (df.S_carries + m_share * g('car') * TCA) / (df.S_team_carries + m_share * TCA)
    att_rate = (df.S_attempts + m_share * g('att') * TPA) / (df.S_team_pass_att + m_share * TPA)
    k_t, k_c, k_a = P['k_tgt'], P['k_car'], P['k_att']  # pseudo-counts for efficiency shrinkage
    catch = (df.S_receptions + k_t * g('cr')) / (df.S_targets + k_t)
    ypt = (df.S_receiving_yards + k_t * g('ypt')) / (df.S_targets + k_t)
    ypc = (df.S_rushing_yards + k_c * g('ypc')) / (df.S_carries + k_c)
    ypa = (df.S_passing_yards + k_a * g('ypa')) / (df.S_attempts + k_a)
    X = vol_X(df)
    mu_tp = X @ vol['pass']; mu_tc = X @ vol['rush']
    out = pd.DataFrame(index=df.index)
    out['team_pass_mu'] = mu_tp; out['team_rush_mu'] = mu_tc
    out['targets_mu'] = tgt_rate * mu_tp
    out['receptions_mu'] = out.targets_mu * catch
    out['rec_yds_mu'] = out.targets_mu * ypt
    out['carries_mu'] = car_rate * mu_tc
    out['rush_yds_mu'] = out.carries_mu * ypc
    out['pass_att_mu'] = att_rate * mu_tp
    out['pass_yds_mu'] = out.pass_att_mu * ypa
    return out


def vol_X(df):
    return np.column_stack([np.ones(len(df)), df.T_pass.values, df.D_pass.values, df.T_rush.values, df.D_rush.values,
                            df.team_spread.values, df.total_line.values])


def fit_volume(df_train):
    t = df_train.drop_duplicates(['game_id', 'team']).dropna(subset=['T_pass', 'D_pass', 'T_rush', 'D_rush', 'team_spread', 'total_line'])
    X = vol_X(t)
    bp = np.linalg.lstsq(X, t.team_pass_att.values, rcond=None)[0]
    br = np.linalg.lstsq(X, t.team_carries.values, rcond=None)[0]
    return dict(pass_=bp, rush=br, **{'pass': bp})
