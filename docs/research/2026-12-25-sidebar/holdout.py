# Tune each slider on everything before the last 5 years, then score it on those 5 years.
import sys, importlib.util
from concurrent.futures import ProcessPoolExecutor
from argus import data
from argus.strategy import find
from argus.walk import simulate, walk_forward
from argus.score import measures
G={"breakout":[(h,l) for h in range(10,205,10) for l in range(5,105,5) if l<=h],"buy_the_dip":range(15,46),"momentum":range(10,301,5),
"moving_average_cross":[(a,b) for a in range(5,105,5) for b in range(20,305,10) if a<b],"steady_risk":[x/100 for x in range(5,51)]}
def one(t):
    p=data.get(t,data.saved_only); df=data.adjust(p.frame); m=p.market; idx=df.index[2*m.days:]; cut=5*m.days; out=[]
    import pandas as pd
    risk=lambda r: measures(r,m.days)["risk"]
    hold=simulate(df,pd.Series(1.0,index=idx),m.cost).returns
    for s in find()[0]:
        wf=simulate(df,walk_forward(df,s,m)[0].position,m.cost).returns
        runs=[(x,simulate(df,s.position(df,x).reindex(idx),m.cost).returns) for x in G[s.id]]
        x,r=max(runs,key=lambda q:risk(q[1].iloc[:-cut]))
        out.append((t,s.id,x,risk(r.iloc[:-cut]),risk(hold.iloc[:-cut]),risk(r.iloc[-cut:]),risk(hold.iloc[-cut:]),risk(wf.iloc[-cut:])))
    return out
if __name__=="__main__":
    T=["1155.KL","AAPL","NVDA","TSLA","U11.SI","USO","^GSPC"]
    with ProcessPoolExecutor(4) as pool: rows=[r for o in pool.map(one,T) for r in o]
    print("ticker strategy best-setting | before: yours hold | last 5y: yours hold tested")
    for r in rows: print(f"{r[0]:8}{r[1]:21}{str(r[2]):11}| {r[3]:5.2f} {r[4]:5.2f} | {r[5]:5.2f} {r[6]:5.2f} {r[7]:5.2f}")
    b=[r for r in rows if r[3]>r[4]]
    print(len(b),"of",len(rows),"tuned beat holding before;",sum(r[5]>r[6] for r in b),"of those still did after. All: yours>hold after",sum(r[5]>r[6] for r in rows),"tested>hold after",sum(r[7]>r[6] for r in rows),"yours>tested after",sum(r[5]>r[7] for r in rows))
    print("mean before %.2f after %.2f | hold before %.2f after %.2f"%tuple(sum(r[i] for r in rows)/len(rows) for i in (3,5,4,6)))
