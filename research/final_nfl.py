"""Final NFL props model: fit on 2022-24, judge on 2025 + 2026 (through week 12). Writes fitted.json and scorecard."""
import numpy as np, pandas as pd, json, warnings
from scipy import stats, optimize
warnings.filterwarnings('ignore')
from nflmodel import PG, build_features, fit_priors, project, fit_volume
from vacated import vacated_multipliers
from eval_means import MKT, naive

P = dict(a=0.75, b=0.25, team_a=0.9, m_share=1, m_eff=20, k_tgt=20, k_car=40, k_att=80)
FAM = {'receptions': 'nb', 'rec_yds': 'gamma', 'rush_att': 'nb', 'rush_yds': 'gamma', 'pass_att': 'nb', 'pass_yds': 'norm'}

df = build_features(pd.read_parquet(PG), P)
pr = fit_priors(df)
vol = fit_volume(df[df.season.between(2022, 2024)])
df = vacated_multipliers(df, P, pr)
f = pd.concat([df, project(df, P, pr, vol)], axis=1)
f['pass_att_mu'] *= f.m_att; f['pass_yds_mu'] *= f.m_att       # QB-out adjustment only
f = f[(f.P_cnt >= 3) & f.T_pass.notna() & f.D_pass.notna() & f.team_spread.notna()]
f = naive(f, [v[0] for v in MKT.values()])
sig = lambda z: 1 / (1 + np.exp(-z)); lg = lambda p: np.log(p / (1 - p))
ll = lambda p, y: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def p_raw(fam, th, mu, L):
    if fam == 'nb':
        c, r = th; m = c * mu; return stats.nbinom.sf(np.floor(L), r, r / (r + m))
    if fam == 'gamma':
        c, k = th; m = c * mu + 1; return stats.gamma.sf(L + 1, k, scale=m / k)
    c, s0, s1 = th; return stats.norm.sf(L, c * mu, np.maximum(s0 + s1 * c * mu, 1.0))


def fit_dist(fam, y, mu):
    if fam == 'nb':
        nll = lambda t: -stats.nbinom.logpmf(np.round(y), np.exp(t[1]), np.exp(t[1]) / (np.exp(t[1]) + t[0] * mu)).sum()
        t = optimize.minimize(nll, [1, 2], method='Nelder-Mead').x; return [t[0], float(np.exp(t[1]))]
    if fam == 'gamma':
        yy = np.clip(y, 0, None)
        nll = lambda t: -stats.gamma.logpdf(yy + 1, np.exp(t[1]), scale=(t[0] * mu + 1) / np.exp(t[1])).sum()
        t = optimize.minimize(nll, [1, 1], method='Nelder-Mead').x; return [t[0], float(np.exp(t[1]))]
    nll = lambda t: -stats.norm.logpdf(y, t[0] * mu, np.maximum(t[1] + t[2] * t[0] * mu, 1.0)).sum()
    return list(optimize.minimize(nll, [1, 10, .3], method='Nelder-Mead', options=dict(maxiter=4000)).x)


line_of = lambda x: np.floor(x) + 0.5
fitted = {}; score = []; calib = []
rng = np.random.default_rng(11)
for mk, (act, mod, elig) in MKT.items():
    g = f[elig(f) & f['L8_' + act].notna()]
    tr = g[g.season.between(2022, 2024)]; te = g[g.season >= 2025]
    fam = FAM[mk]; th = fit_dist(fam, tr[act].values, tr[mod].values)
    Ltr = line_of(tr['L8_' + act].values); ytr = (tr[act].values > Ltr).astype(float)
    ztr = lg(np.clip(p_raw(fam, th, tr[mod].values, Ltr), 1e-4, 1 - 1e-4))
    nll = lambda w: -np.mean(ytr * np.log(sig(w[0] + w[1] * ztr)) + (1 - ytr) * np.log(1 - sig(w[0] + w[1] * ztr)))
    w = optimize.minimize(nll, [0, 1]).x
    fitted[mk] = dict(family=fam, dist=[float(x) for x in th], recal=[float(w[0]), float(w[1])])
    L = line_of(te['L8_' + act].values); y = (te[act].values > L).astype(float)
    p = sig(w[0] + w[1] * lg(np.clip(p_raw(fam, th, te[mod].values, L), 1e-4, 1 - 1e-4)))
    base = ytr.mean()
    d = (-(y * np.log(base) + (1 - y) * np.log(1 - base))) - (-(y * np.log(p) + (1 - y) * np.log(1 - p)))
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    score.append(dict(market=mk, n_test=len(te), mae_model=np.mean(np.abs(te[act] - te[mod] * th[0])), mae_last8=np.mean(np.abs(te[act] - te['L8_' + act])),
                      ll_model=ll(p, y), ll_base=ll(np.full(len(y), base), y), gain=d.mean(), gain_lo=np.percentile(bs, 2.5), gain_hi=np.percentile(bs, 97.5),
                      acc_model=np.mean((p > 0.5) == y), acc_base=max(y.mean(), 1 - y.mean())))
    ptr = sig(w[0] + w[1] * ztr)
    for per, pp, yy in [('tune', ptr, ytr), ('test', p, y)]:
        for lo, hi in [(0, .35), (.35, .45), (.45, .55), (.55, .65), (.65, 1)]:
            s = (pp >= lo) & (pp < hi)
            if s.sum(): calib.append(dict(market=mk, per=per, bucket=f'{lo:.2f}-{hi:.2f}', n=int(s.sum()), pred=pp[s].mean(), actual=yy[s].mean()))
S = pd.DataFrame(score); C = pd.DataFrame(calib)
print(S.round(4).to_string(index=False)); print(C.round(3).to_string(index=False))
json.dump(dict(P=P, priors={k: {kk: float(vv) for kk, vv in v.items()} for k, v in pr.items()},
               vol={'pass': [float(x) for x in vol['pass']], 'rush': [float(x) for x in vol['rush']]}, markets=fitted),
          open('fitted.json', 'w'), indent=1)
S.to_csv('scorecard.csv', index=False); C.to_csv('calibration.csv', index=False)
print(json.dumps(fitted, indent=1)); print('vol', np.round(vol['pass'], 4), np.round(vol['rush'], 4))
