"""Turn mean projections into P(over line). Fit on 2022-24, test on 2025-26.
Proxy line (no historical prop lines yet): the player's last-8-game average rounded to the nearest .5 (never a whole number).
This is NOT a market test; it checks that probabilities are calibrated and beat a naive forecaster."""
import numpy as np, pandas as pd, sys, json
from scipy import stats, optimize
from eval_means import run, naive, MKT

P = dict(a=0.75, b=0.25, team_a=0.9, m_share=1, m_eff=20, k_tgt=20, k_car=40, k_att=80)
res, f, vol, pr = run(P)
f = naive(f, [v[0] for v in MKT.values()])
COUNT = {'receptions', 'rush_att', 'pass_att'}


def nb_sf(L, mu, r):  # P(X > L) for NegBin with mean mu, size r
    p = r / (r + mu)
    return stats.nbinom.sf(np.floor(L), r, p)


def nb_nll(params, y, mu):
    c, logr = params; r = np.exp(logr); m = c * mu; p = r / (r + m)
    return -stats.nbinom.logpmf(y, r, p).sum()


def norm_nll(params, y, mu):
    c, s0, s1 = params; sd = np.maximum(s0 + s1 * c * mu, 1.0)
    return -stats.norm.logpdf(y, c * mu, sd).sum()


def gamma_nll(params, y, mu):  # shifted so y+1 > 0 handles zeros
    c, logk = params; k = np.exp(logk); m = c * mu + 1
    return -stats.gamma.logpdf(y + 1, k, scale=m / k).sum()


def fit(mk, q, fam, mucol):
    y, mu = q[MKT[mk][0]].values, q[mucol].values
    if fam == 'nb':
        r = optimize.minimize(nb_nll, [1.0, 2.0], args=(y.round(), mu), method='Nelder-Mead'); return r.x
    if fam == 'norm':
        r = optimize.minimize(norm_nll, [1.0, 10, 0.3], args=(y, mu), method='Nelder-Mead', options=dict(maxiter=4000)); return r.x
    if fam == 'gamma':
        yy = np.clip(y, 0, None)
        r = optimize.minimize(gamma_nll, [1.0, 1.0], args=(yy, mu), method='Nelder-Mead'); return r.x


def p_over(fam, th, mu, L):
    if fam == 'nb':
        c, logr = th; return nb_sf(L, c * mu, np.exp(logr))
    if fam == 'norm':
        c, s0, s1 = th; return stats.norm.sf(L, c * mu, np.maximum(s0 + s1 * c * mu, 1.0))
    if fam == 'gamma':
        c, logk = th; k = np.exp(logk); m = c * mu + 1; return stats.gamma.sf(L + 1, k, scale=m / k)


def line_of(x):  # nearest .5
    return np.floor(x) + 0.5


ll = lambda p, y: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
out = {}; report = []
for mk, (act, mod, elig) in MKT.items():
    g = f[elig(f) & f['L8_' + act].notna()].copy()
    tr = g[g.season.between(2022, 2024)]; te = g[g.season >= 2025]
    fams = ['nb'] if mk in COUNT else ['norm', 'gamma']
    best = None
    for fam in fams:
        th = fit(mk, tr, fam, mod); thn = fit(mk, tr, fam, 'L8_' + act)  # naive: same family on last-8 average
        for per, q in [('tune', tr), ('test', te)]:
            L = line_of(q['L8_' + act].values); y = (q[act].values > L).astype(float)
            pm = np.clip(p_over(fam, th, q[mod].values, L), 1e-4, 1 - 1e-4)
            pn = np.clip(p_over(fam, thn, q['L8_' + act].values, L), 1e-4, 1 - 1e-4)
            report.append(dict(market=mk, fam=fam, per=per, n=len(q), over_rate=y.mean(), model_ll=ll(pm, y), naive_ll=ll(pn, y),
                               coin=ll(np.full(len(y), 0.5), y), model_acc=np.mean((pm > 0.5) == y), mean_p=pm.mean()))
        tune_ll = [r for r in report if r['market'] == mk and r['fam'] == fam and r['per'] == 'tune'][0]['model_ll']
        if best is None or tune_ll < best[1]: best = (fam, tune_ll, th)
    out[mk] = dict(fam=best[0], params=list(map(float, best[2])))
R = pd.DataFrame(report)
print(R.round(4).to_string(index=False))
print(json.dumps(out, indent=1))
json.dump(dict(P=P, dist=out, vol={k: list(map(float, v)) for k, v in vol.items() if k in ('pass', 'rush')}, priors=pr),
          open('fitted.json', 'w'), indent=1)
