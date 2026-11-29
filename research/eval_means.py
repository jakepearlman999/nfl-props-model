"""Mean-projection accuracy: model vs naive baselines, tune 2022-24, test 2025-26 (walk-forward features)."""
import numpy as np, pandas as pd, sys, itertools, json
from nflmodel import PG, build_features, fit_priors, project, fit_volume

MKT = {  # market: (actual column, model column, eligibility mask fn)
    'receptions': ('receptions', 'receptions_mu', lambda f: f.targets_mu >= 3.5),
    'rec_yds': ('receiving_yards', 'rec_yds_mu', lambda f: f.targets_mu >= 3.5),
    'rush_att': ('carries', 'carries_mu', lambda f: f.carries_mu >= 8),
    'rush_yds': ('rushing_yards', 'rush_yds_mu', lambda f: f.carries_mu >= 8),
    'pass_att': ('attempts', 'pass_att_mu', lambda f: f.pass_att_mu >= 20),
    'pass_yds': ('passing_yards', 'pass_yds_mu', lambda f: f.pass_att_mu >= 20),
}


def run(P, verbose=False):
    df = pd.read_parquet(PG)
    df = build_features(df, P)
    pr = fit_priors(df)
    tr = df[df.season.between(2022, 2024)]
    vol = fit_volume(tr)
    proj = project(df, P, pr, vol)
    f = pd.concat([df, proj], axis=1)
    f = f[(f.P_cnt >= 3) & f.T_pass.notna() & f.D_pass.notna() & f.team_spread.notna()]
    # naive baselines: average of the player's last 8 games (prior only)
    res = {}
    for mk, (act, mod, elig) in MKT.items():
        g = f[elig(f)]
        for per, q in [('tune', g[g.season.between(2022, 2024)]), ('test', g[g.season >= 2025])]:
            res[(mk, per)] = dict(n=len(q), mae=np.mean(np.abs(q[act] - q[mod])))
    return res, f, vol, pr


def naive(f, cols):
    d = pd.read_parquet(PG).sort_values(['gameday', 'gametime', 'game_id'])
    for c in cols:
        d['L8_' + c] = d.groupby('player_id')[c].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())
    return f.merge(d[['game_id', 'player_id'] + ['L8_' + c for c in cols]], on=['game_id', 'player_id'], how='left')


if __name__ == '__main__':
    grid = list(itertools.product([0.85, 0.9, 0.95], [0.5, 0.75], [2, 4], [30, 80]))
    rows = []
    for a, b, ms, ke in grid:
        P = dict(a=a, b=b, team_a=0.9, m_share=ms, m_eff=ke, k_tgt=ke, k_car=ke * 2, k_att=ke * 4)
        res, *_ = run(P)
        row = dict(a=a, b=b, m_share=ms, k=ke)
        for (mk, per), v in res.items(): row[f'{mk}_{per}'] = v['mae']
        rows.append(row); print(row, file=sys.stderr, flush=True)
    R = pd.DataFrame(rows)
    tunecols = [c for c in R if c.endswith('_tune')]
    # normalize each market MAE by its best to combine
    R['score'] = sum(R[c] / R[c].min() for c in tunecols) / len(tunecols)
    R.sort_values('score').to_csv('grid_means.csv', index=False)
    print(R.sort_values('score').head(5).round(3).to_string())
