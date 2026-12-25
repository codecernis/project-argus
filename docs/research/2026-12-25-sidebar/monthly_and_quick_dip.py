# The two suggested strategies, walk-forward like the rest, next to holding and the moving average cross.
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from argus import data
from argus.strategy import Strategy, find
from argus.walk import simulate, walk_forward
from argus.score import measures, luck
from hold import spells
class Quick(Strategy):
    name="Quick dip"; description="x"; settings=[(5,5),(10,5),(10,10)]
    def position(self,p,s):
        c=p.Close; d=c.diff(); a=lambda m:m.ewm(alpha=1/2,min_periods=2,adjust=False).mean()
        u,v=a(d.clip(lower=0)),a((-d).clip(lower=0)); rsi=100*u/(u+v)
        m=pd.Series(np.nan,index=c.index); m[c>c.rolling(s[1]).mean()]=0.0
        m[(rsi<s[0])&(c>c.rolling(200).mean())]=1.0
        return m.ffill().fillna(0.0)
    holding=cash=label=lambda self,s:str(s)
class Monthly(Strategy):
    name="Monthly trend"; description="x"; settings=[10]
    def position(self,p,s):
        # Decided on the first close of a new month, so nothing needs to know which day is a month's last.
        c=p.Close; new=pd.Series(c.index.month,index=c.index).diff().fillna(0)!=0
        m=pd.Series(np.nan,index=c.index); on=(c>c.rolling(s*21).mean()).astype(float); m[new]=on[new]
        return m.ffill().fillna(0.0)
    holding=cash=label=lambda self,s:str(s)
def one(t):
    p=data.get(t,data.saved_only); df=data.adjust(p.frame); m=p.market; idx=df.index[2*m.days:]
    h=measures(simulate(df,pd.Series(1.0,index=idx),m.cost).returns,m.days); o=[(t,"holding",h,None,[],0)]
    for s in [Quick(),Monthly(),next(x for x in find()[0] if x.id=="moving_average_cross")]:
        sim=simulate(df,walk_forward(df,s,m)[0].position,m.cost); o.append((t,s.name,measures(sim.returns,m.days),luck(df,sim,m),spells(sim.held),sim.trades/(len(sim.held)/m.days)))
    return o
if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool: rows=[r for o in pool.map(one,["1155.KL","AAPL","NVDA","TSLA","U11.SI","USO","^GSPC"]) for r in o]
    for t,n,g,l,s,y in rows: print(f"{t:8}{n:22}{g['annual']:+7.1%} drop {g['drop']:.0%} risk {g['risk']:.2f} luck {'-' if l is None else f'{l:.0%}'} trades/yr {y:.1f}")
    for n in ["Quick dip","Monthly trend"]:
        a=np.array(sum((r[4] for r in rows if r[1]==n),[])); print(n,"days held 10/50/90/max",np.percentile(a,[10,50,90]).round(),a.max(),len(a))
