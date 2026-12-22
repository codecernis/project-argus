import json, numpy as np, pandas as pd
D=json.load(open('/Users/kyle-osx/developer/project/argus-brainstorm/spike/data.json')); d=pd.DatetimeIndex(D['dates'])
R=pd.DataFrame(D['ret'],d); cash=pd.Series(D['cash'],d); h=pd.Series(D['held']['trend'],d)
sw=h.diff().abs().fillna(0)
R['trend late 5 days']=(lambda p:p*R.hold+(1-p)*cash-p.diff().abs().fillna(0)*.0005)(h.shift(5).fillna(0))
R['trend, 0.5% cost']=R.trend-sw*.0045
starts=R.groupby(d.to_period('M')).head(1).index
def need(k,y,m):
    r=[]
    for a in starts:
        b=a+pd.DateOffset(years=y)
        if b>d[-1]:break
        r.append((a.year,50000*np.prod(1+R.loc[a:b,k].iloc[1:])>=m))
    return pd.DataFrame(r,columns=['y','ok'])
for y,m in((2,54000),(5,60000),(10,80000)):
    print(y,'years',m,{k:round(need(k,y,m).ok.mean(),2) for k in ['trend','trend late 5 days','trend, 0.5% cost','hold','mix','cautious']})
print('switches a year',round(sw.sum()/(len(d)/252),2))
for a,b in(('1963','1986'),('1987','2006'),('2007','2026')):
    x=R[a:b]; yr=len(x)/252; f=lambda k:(lambda g:(round(g.iloc[-1]**(1/yr)-1,3),round((g/g.cummax()-1).min(),2)))((1+x[k]).cumprod())
    print(a,b,{k:f(k) for k in('trend','trend, 0.5% cost','hold','mix')})
