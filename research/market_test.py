"""The real test: model vs sportsbook prop lines (OddsPapi history: DraftKings, FanDuel, Pinnacle), 2026 weeks 1-12.

For each player-prop at each book, use the 'main' line (the line whose over/under prices are closest to even at close),
remove the margin from that book's closing over/under prices, and compare with the model's probability at that line.
Model probabilities come from replaying each week with only earlier games (same code as production).

  python research/market_test.py <path to nfl-prop-lines/oddspapi> <nflverse cache dir>
"""
import csv, glob, gzip, json, math, os, re, sys, unicodedata
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
ODP, CACHE = sys.argv[1], sys.argv[2]
os.environ.update(NFL_CACHE=CACHE, NFL_OFFLINE='1', NFL_REFRESH='0')
import run_projections as R  # noqa: E402

PARAMS = R.PARAMS
ACT = dict(receptions='receptions', rec_yds='receiving_yards', rush_att='carries', rush_yds='rushing_yards', pass_att='attempts', pass_yds='passing_yards')


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r"[.'’\-]", ' ', s); s = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def flip(n):  # "Last, First" -> "First Last"
    return ' '.join(reversed([x.strip() for x in str(n).split(',', 1)])) if ',' in str(n) else str(n)


def p_model(mk, mean, line):
    m = PARAMS['markets'][mk]; fam, th, (a, b) = m['family'], m['dist'], m['recal']
    if fam == 'nb':
        r = th[1]; p = stats.nbinom.sf(math.floor(line), r, r / (r + mean))
    elif fam == 'gamma':
        k = th[1]; p = stats.gamma.sf(line + 1, k, scale=(mean + 1) / k)
    else:
        p = stats.norm.sf(line, mean, max(th[1] + th[2] * mean, 1.0))
    p = min(max(p, 1e-4), 1 - 1e-4)
    z = math.log(p / (1 - p)); q = 1 / (1 + math.exp(-(a + b * z)))
    lo, hi = PARAMS['clamp'][mk]
    return min(max(q, lo), hi)


# ---------- market rows
names = {str(p['playerId']): p['playerName'] for p in json.load(gzip.open(f'{ODP}/players.json.gz', 'rt'))}
rows = [r for f in glob.glob(f'{ODP}/props/*.csv.gz') for r in csv.DictReader(gzip.open(f, 'rt'))]
M = pd.DataFrame(rows)
M['player_name'] = M.player_name.where(M.player_name.astype(bool), M.player_id.map(names))
M = M.dropna(subset=['player_name'])
for c in ['line', 'open_price', 'close_price']: M[c] = pd.to_numeric(M[c], errors='coerce')
M['start'] = pd.to_datetime(M.start_time, utc=True)
M['close_age_h'] = (M.start - pd.to_datetime(M.close_time, utc=True)).dt.total_seconds() / 3600
M['gameday'] = M.start.dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
M['key'] = M.player_name.map(flip).map(norm)
side = M.side.str.lower()
over = M[side.str.startswith('over')]; under = M[side.str.startswith('under')]
k = ['fixture_id', 'book', 'prop', 'market_id', 'player_id']
P = over.merge(under[k + ['open_price', 'close_price', 'close_age_h']], on=k, suffixes=('_o', '_u'))
P = P[(P.close_age_h_o <= 3) & (P.close_age_h_u <= 3)]  # closing price must be from the last 3 hours before kickoff
qo, qu = 1 / P.close_price_o, 1 / P.close_price_u
P['mkt_p'] = qo / (qo + qu); P['hold'] = qo + qu - 1
P['dist_even'] = (P.mkt_p - 0.5).abs()
P = P.sort_values('dist_even').groupby(['fixture_id', 'book', 'prop', 'player_id']).head(1)  # main line
print('market pairs (main line, close within 3h):', len(P), P.groupby(['prop', 'book']).size().to_dict(), file=sys.stderr)

# ---------- model replay, weeks 1-12
proj = []
for wk in range(1, 13):
    try:
        f = R.replay(2026, wk)
    except Exception as e:
        print('replay', wk, e, file=sys.stderr); continue
    c = {k_: PARAMS['markets'][k_]['dist'][0] for k_ in ACT}
    f = f.assign(key=f.player_display_name.map(norm),
                 receptions_m=c['receptions'] * f.receptions_mu, rec_yds_m=c['rec_yds'] * f.rec_yds_mu,
                 rush_att_m=c['rush_att'] * f.carries_mu, rush_yds_m=c['rush_yds'] * f.rush_yds_mu,
                 pass_att_m=c['pass_att'] * f.pass_att_mu, pass_yds_m=c['pass_yds'] * f.pass_yds_mu)
    proj.append(f[['key', 'gameday', 'player_display_name', 'team', 'position', 'targets_mu', 'carries_mu', 'pass_att_mu']
                  + [m + '_m' for m in ACT] + list(ACT.values())].assign(week=wk))
J = pd.concat(proj)
D = P.merge(J, on=['key', 'gameday'], how='inner')
E = PARAMS['eligibility']
elig = {'receptions': D.targets_mu >= E['receiving']['targets_mean_min'], 'rec_yds': D.targets_mu >= E['receiving']['targets_mean_min'],
        'rush_att': D.carries_mu >= E['rushing']['carries_mean_min'], 'rush_yds': D.carries_mu >= E['rushing']['carries_mean_min'],
        'pass_att': D.pass_att_mu >= E['passing']['pass_att_mean_min'], 'pass_yds': D.pass_att_mu >= E['passing']['pass_att_mean_min']}
D['eligible'] = False
for mk, mask in elig.items(): D.loc[(D.prop == mk) & mask, 'eligible'] = True
D = D[D.eligible].copy()
D['actual'] = [r[ACT[r.prop]] for _, r in D.iterrows()]
D = D[D.actual != D.line]  # pushes are refunds
D['y'] = (D.actual > D.line).astype(float)
D['model_p'] = [p_model(r.prop, r[r.prop + '_m'], r.line) for _, r in D.iterrows()]
print('matched rows:', len(D), 'of', len(P), file=sys.stderr)

ll = lambda p, y: -(y * np.log(p) + (1 - y) * np.log(1 - p))
D['ll_model'] = ll(D.model_p, D.y); D['ll_mkt'] = ll(D.mkt_p, D.y)
rng = np.random.default_rng(5)
out = []
for (mk, book), q in D.groupby(['prop', 'book']):
    d = (q.ll_model - q.ll_mkt).values
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)] if len(d) > 20 else [np.nan]
    out.append(dict(prop=mk, book=book, n=len(q), over_rate=q.y.mean(), ll_model=q.ll_model.mean(), ll_market=q.ll_mkt.mean(),
                    diff=d.mean(), ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5), hold=q.hold.mean()))
S = pd.DataFrame(out)
print('\n=== Log loss, model vs closing market (diff < 0 means model better)')
print(S.round(4).to_string(index=False))

# ---------- betting test: $1 at the book's price when model edge >= threshold, at OPEN and at CLOSE prices
print('\n=== Betting test: $1 when model chance x price - 1 >= edge (one side per player-prop-book)')
res = []
for when in ['open', 'close']:
    po, pu = D[f'{when}_price_o'], D[f'{when}_price_u']
    ev_o = D.model_p * po - 1; ev_u = (1 - D.model_p) * pu - 1
    for edge in [0.0, 0.03, 0.06]:
        bet_o = (ev_o >= edge) & (ev_o >= ev_u); bet_u = (ev_u >= edge) & (ev_u > ev_o)
        pnl = np.concatenate([np.where(D.y[bet_o] == 1, po[bet_o] - 1, -1), np.where(D.y[bet_u] == 0, pu[bet_u] - 1, -1)])
        if len(pnl) == 0: continue
        bs = [rng.choice(pnl, len(pnl)).mean() for _ in range(2000)]
        res.append(dict(prices=when, edge=edge, bets=len(pnl), roi=pnl.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
print(pd.DataFrame(res).round(4).to_string(index=False))
# by market at open, edge >= 3%
print('\n=== By market, open prices, edge >= 3%')
po, pu = D.open_price_o, D.open_price_u
ev_o = D.model_p * po - 1; ev_u = (1 - D.model_p) * pu - 1
D['pnl'] = np.where((ev_o >= .03) & (ev_o >= ev_u), np.where(D.y == 1, po - 1, -1), np.where((ev_u >= .03) & (ev_u > ev_o), np.where(D.y == 0, pu - 1, -1), np.nan))
print(D.dropna(subset=['pnl']).groupby('prop').pnl.agg(['size', 'mean', 'sum']).round(3).to_string())
# does the line move toward the model? (closing line value)
D['open_p'] = (1 / D.open_price_o) / (1 / D.open_price_o + 1 / D.open_price_u)
D['model_side'] = np.sign(D.model_p - D.open_p)
D['move'] = (D.mkt_p - D.open_p) * D.model_side
print('\n=== Line movement toward the model (open -> close), when model disagrees with the open by 3+ pts')
q = D[(D.model_p - D.open_p).abs() >= 0.03]
print(q.groupby('book').move.agg(['size', 'mean']).round(4).to_string())
D.to_csv(os.path.join(HERE, 'market_test_rows.csv.gz'), index=False)
S.to_csv(os.path.join(HERE, 'market_test_summary.csv'), index=False)
