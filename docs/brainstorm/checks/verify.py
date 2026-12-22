import yfinance as yf, pandas as pd, numpy as np
c=yf.Ticker('^GSPC').history(period='max',auto_adjust=False).Close.dropna(); c.index=c.index.tz_localize(None).normalize(); c=c.iloc[:-1]
r=c.pct_change().fillna(0); s=(c.rolling(50).mean()>c.rolling(200).mean()).astype(float)
m=(s.shift(2).fillna(0)*r-s.shift(1).diff().abs().fillna(0)*.0002).iloc[260:]; pos=s.shift(2).fillna(0).iloc[260:]; h=r.iloc[260:]
dd=lambda g:(g/g.cummax()-1).min()
rows=[]
for a in pd.date_range(h.index[0],h.index[-1],freq='MS'):
    b=a+pd.DateOffset(years=10)
    if b>h.index[-1]:break
    H=(1+h[a:b]).cumprod();M=(1+m[a:b]).cumprod();w=pos[a:b].mean();E=(1+w*h[a:b]).cumprod();S=.7*H/H.iloc[0]+.3
    rows.append((dd(M)>dd(H),dd(M)>dd(E),(0>=-.2),dd(H)<-.2, dd(S)<-.2 or S.iloc[-1]<1,dd(H)<-.2 or H.iloc[-1]<1,w))
o=pd.DataFrame(rows,columns='ma<hold ma<equalmix x hold>20 cash_beats_70 cash_beats_hold exposure'.split())
print(len(o),o.mean().round(3).to_dict())
# 20% down / 20% up bear count
n=0;up=True;ext=c.iloc[0]
for v in c:
    if up:
        ext=max(ext,v)
        if v<=.8*ext:n+=1;up=False;ext=v
    else:
        ext=min(ext,v)
        if v>=1.2*ext:up=True;ext=v
print('bear markets, 20% down/20% up:',n)
x=c['1937':'1938'];p=x.idxmax();print('1937-38',round(x[p:].min()/x[p]-1,3))
k=yf.Ticker('^N225').history(period='max',auto_adjust=False).Close.dropna();p=k[:'1995'].idxmax();a=k[p:];print('Nikkei peak',p.date(),'regained',a[a>k[p]].index[0].date())
