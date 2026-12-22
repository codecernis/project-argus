import yfinance as yf, pandas as pd, numpy as np
d=yf.Ticker('^GSPC').history(period='max',auto_adjust=False)
c=d.Close.dropna(); c.index=c.index.tz_localize(None).normalize()
r=c.pct_change().fillna(0)
# decided at close, earns from the close after next day: 1-day lag, 2bp one-way cost, cash earns 0. index only, no dividends
sig={'hold':pd.Series(1.0,c.index),
'ma50/200':(c.rolling(50).mean()>c.rolling(200).mean()).astype(float),
'momentum252':(c>c.shift(252)).astype(float),
'steady15%':(0.15/(r.rolling(20).std()*252**.5)).clip(upper=1).fillna(0)}
ret={k:(s.shift(2).fillna(0)*r-s.shift(1).diff().abs().fillna(0)*0.0002) for k,s in sig.items()}
R=pd.DataFrame(ret).iloc[260:]
print('data',R.index[0].date(),R.index[-1].date())
starts=pd.date_range(R.index[0],R.index[-1],freq='MS')
for Y in (5,10,15):
    out=[]
    for a in starts:
        b=a+pd.DateOffset(years=Y)
        if b>R.index[-1]: break
        g=(1+R.loc[a:b]).cumprod(); dd=(g/g.cummax()-1).min()
        out.append(dict(**{'e_'+k:g[k].iloc[-1] for k in g},**{'d_'+k:dd[k] for k in g}))
    o=pd.DataFrame(out); print(f'\n{Y}-year runs: {len(o)} overlapping starts')
    for x in(.2,.3,.4): print(f'  hold falls over {x:.0%}: {(o.d_hold<-x).mean():.0%}')
    for k in list(sig)[1:]:
        print(f'  {k}: more money than hold {(o["e_"+k]>o.e_hold).mean():.0%}, smaller worst drop {(o["d_"+k]>o.d_hold).mean():.0%}, median worst drop {o["d_"+k].median():.0%} (hold {o.d_hold.median():.0%})')
# distinct crises
def eps(c,x):
    n=[];pk=c.iloc[0];pd_=c.index[0];lo=pk;ld=pd_
    for t,v in c.items():
        if v>=pk:
            if lo/pk-1<=-x:n.append((str(pd_.date()),str(ld.date()),round(lo/pk-1,2)))
            pk=v;pd_=t;lo=v;ld=t
        elif v<lo: lo=v;ld=t
    if lo/pk-1<=-x:n.append((str(pd_.date()),str(ld.date()),round(lo/pk-1,2)))
    return n
e=eps(c,.2); print('\nfalls of 20%+ from a record high:',len(e)); print(*e,sep='\n')
