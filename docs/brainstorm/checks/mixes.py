# ROUGH: S&P price + flat 3%/yr dividends, 10y bond return from ^TNX yield, cash from ^IRX. 10-year runs, monthly starts. Sleeves drift, no rebalancing between them.
import yfinance as yf, pandas as pd, numpy as np, itertools
def g(t):
    c=yf.Ticker(t).history(period='max',auto_adjust=False).Close.dropna(); c.index=c.index.tz_localize(None).normalize(); return c.iloc[:-1]
sp,tn,ir=g('^GSPC'),g('^TNX'),g('^IRX'); print({k:str(v.index[0].date()) for k,v in dict(sp=sp,tnx=tn,irx=ir).items()})
c=sp['1962':]; y=(tn/100).reindex(c.index).ffill().bfill(); rf=((ir/100).reindex(c.index).ffill().bfill()/252).shift(1).fillna(0)
r=c.pct_change().fillna(0)+.03/252
y0=y.shift(1).bfill(); dur=(1-(1+y/2)**-20)/y; b=(y0/252-dur*(y-y0)).fillna(0)
me=c.groupby(c.index.to_period('M')).tail(1); f=(me>me.rolling(10).mean()).astype(float).reindex(c.index).ffill().fillna(0)
st=(.15/(r.rolling(20).std()*252**.5)).clip(upper=1).fillna(0)
d=c.diff(); rsi=100-100/(1+d.clip(lower=0).ewm(alpha=1/14).mean()/(-d.clip(upper=0)).ewm(alpha=1/14).mean())
p=0;L=[]
for v in rsi: p=1 if v<30 else 0 if v>55 else p; L.append(p)
dip=pd.Series(L,c.index,dtype=float)
rule=lambda s:(lambda w:w*r+(1-w)*rf-w.diff().abs().fillna(0)*.0005)(s.shift(2).fillna(0))
R=pd.DataFrame({'hold':r,'60/40':.6*r+.4*b,'10month':rule(f),'steady':rule(st),'dip':rule(dip),'cash':rf}).iloc[260:]
N=list(R); ws=[w for w in itertools.product(range(5),repeat=6) if sum(w)==4 and sum(x>0 for x in w[:5])<=3]; W=np.array(ws)/4
runs=[]
for a in pd.date_range(R.index[0],R.index[-1],freq='MS'):
    e=a+pd.DateOffset(years=10)
    if e>R.index[-1]:break
    G=(1+R[a:e]).cumprod().to_numpy(); P=G@W.T; dd=(P/np.maximum.accumulate(P)-1).min(0); runs.append((a,dd,P[-1],G[-1,5]))
D=np.array([x[1] for x in runs]);E_=np.array([x[2] for x in runs]);C=np.array([x[3] for x in runs]);dec=np.array([x[0].year//10*10 for x in runs])
print(len(runs),'overlapping runs',runs[0][0].date(),'to',runs[-1][0].date(),'|',len(W),'mixes')
name=lambda w:' '.join(f'{n}{int(100*x)}' for n,x in zip(N,w) if x)
for i,n in enumerate(N):
    j=[k for k,w in enumerate(W) if w[i]==1][0]; print(f'{n:8} alone: median worst fall {np.median(D[:,j]):.0%}, median money x{np.median(E_[:,j]):.2f}')
goal=E_>(C*1.02**10)[:,None]
for lim in(.10,.15,.20,.25,.30):
    ok=(D>=-lim)&goal; o=ok.mean(0).argsort()[::-1]
    print(f'limit {lim:.0%}: any mix passes {ok.any(1).mean():.0%} | median mix {np.median(ok.mean(0)):.0%}'); 
    for k in o[:3]: print(f'    {ok[:,k].mean():.0%}  {name(W[k])}  by start decade',{int(q):round(float(ok[dec==q,k].mean()),2) for q in np.unique(dec)})
