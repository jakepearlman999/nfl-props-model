import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import optimize
exec(open('eval_dist.py').read().split("ll = lambda")[0])  # reuse fitted pieces (f, fit, p_over, line_of)
ll = lambda p, y: -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
lg = lambda p: np.log(p/(1-p)); sig = lambda z: 1/(1+np.exp(-z))
best_fam = {'receptions':'nb','rec_yds':'gamma','rush_att':'nb','rush_yds':'gamma','pass_att':'nb','pass_yds':'norm'}
rows=[]
for mk,(act,mod,elig) in MKT.items():
    g=f[elig(f)&f['L8_'+act].notna()].copy(); tr=g[g.season.between(2022,2024)]; te=g[g.season>=2025]
    fam=best_fam[mk]; th=fit(mk,tr,fam,mod)
    def feats(q):
        L=line_of(q['L8_'+act].values); y=(q[act].values>L).astype(float)
        p=np.clip(p_over(fam,th,q[mod].values,L),1e-4,1-1e-4); return lg(p),y
    ztr,ytr=feats(tr); zte,yte=feats(te)
    # logistic recalibration y ~ a + b*logit(p)
    nll=lambda w,z,y: -np.mean(y*np.log(sig(w[0]+w[1]*z))+(1-y)*np.log(1-sig(w[0]+w[1]*z)))
    w=optimize.minimize(nll,[0,1],args=(ztr,ytr)).x
    base=ytr.mean()
    # bootstrap the test improvement over base rate
    pr_=sig(w[0]+w[1]*zte); d=(-(yte*np.log(pr_)+(1-yte)*np.log(1-pr_)))-(-(yte*np.log(base)+(1-yte)*np.log(1-base)))
    bs=[np.random.default_rng(i).choice(d,len(d)).mean() for i in range(1000)]
    rows.append(dict(market=mk,slope_b=w[1],test_recal=ll(pr_,yte),test_base=ll(np.full(len(yte),base),yte),
                     gain=-d.mean(),ci_lo=-np.percentile(bs,97.5),ci_hi=-np.percentile(bs,2.5),acc=np.mean((pr_>.5)==yte),base_acc=max(yte.mean(),1-yte.mean())))
print(pd.DataFrame(rows).round(4).to_string(index=False))
