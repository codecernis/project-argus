# How long each strategy stays in, in calendar days: as tested, and at the ends of the sliders.
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from argus import data
from argus.strategy import find
from argus.walk import simulate, walk_forward
E={"breakout":[(10,5),(200,100)],"buy_the_dip":[15,45],"momentum":[10,300],"moving_average_cross":[(5,20),(100,300)],"steady_risk":[.05,.5]}
def spells(h):
    on=(h>0).to_numpy(); d=h.index; out=[]; s=None
    for i,x in enumerate(on):
        if x and s is None: s=i
        if not x and s is not None: out.append((d[i]-d[s]).days); s=None
    return out          # one still open at the end is left out
def one(t):
    p=data.get(t,data.saved_only); df=data.adjust(p.frame); m=p.market; idx=df.index[2*m.days:]; o=[]
    for s in find()[0]:
        for name,pos in [("tested",walk_forward(df,s,m)[0].position)]+[(str(x),s.position(df,x).reindex(idx)) for x in E[s.id]]:
            sim=simulate(df,pos,m.cost); o.append((s.id,name,t,spells(sim.held),float((sim.held>0).mean()),sim.trades/(len(sim.held)/m.days)))
    return o
if __name__=="__main__":
    T=["1155.KL","AAPL","NVDA","TSLA","U11.SI","USO","^GSPC"]
    with ProcessPoolExecutor(4) as pool: rows=[r for o in pool.map(one,T) for r in o]
    seen=[]
    for r in rows:
        if r[:2] not in seen: seen.append(r[:2])
    print("days held: 10% / middle / 90% / longest | spells | time in | trades a year")
    for k in seen:
        g=[r for r in rows if r[:2]==k]; a=np.array(sum((r[3] for r in g),[]) or [0])
        print(f"{k[0]:21}{k[1]:12} {np.percentile(a,10):5.0f} {np.median(a):5.0f} {np.percentile(a,90):6.0f} {a.max():6d} | {len(a):5d} | {np.mean([r[4] for r in g]):.0%} | {np.mean([r[5] for r in g]):.1f}")
