from common import *
c,r,div,rf=load(); st=streams(c,r,div,rf); W=windows(c.index)
print(c.index[0],c.index[-1],len(c),'runs',len(W),'last bars',c.iloc[-2:].round(1).to_dict())
D={k:maxdd(mat(st[k],W)) for k in st}
for x in(.2,.3,.4): print('hold falls >',x,(D['hold'][0]<-x).mean().round(3))
for k in('ma','mom','vol','mix3'): print(k,'more money',(D[k][1]>D['hold'][1]).mean().round(3),'smaller fall',(D[k][0]>D['hold'][0]).mean().round(3),'median fall',np.median(D[k][0]).round(3))
n=pd.Series(1,c.index).groupby(c.index.year).sum(); print('trading days/yr: 1928-51 mean',n[1928:1951].mean(),'1953-2025',n[1953:2025].mean())
# same-close look-ahead effect, and no lag at all
s=signals(c,r)
for lag in(0,1,2):
  for k in('ma','mom','vol'):
    e=s[k].shift(lag).fillna(0).to_numpy(); d,g=maxdd(mat(e*r,W)); print('lag',lag,k,(g>D['hold'][1]).mean().round(3),(d>D['hold'][0]).mean().round(3))
# calendar-year aware parameters before Oct 1952 (Saturday trading): time-based lookbacks
pr=pd.Series(r,c.index); m=c>c.reindex(c.index-pd.DateOffset(years=1),method='ffill').to_numpy(); e=m.astype(float).shift(2).fillna(0).to_numpy(); d,g=maxdd(mat(e*r,W)); print('mom calendar year',(g>D['hold'][1]).mean().round(3),(d>D['hold'][0]).mean().round(3))
# bear markets by the usual 20% down / 20% up rule vs record-high rule
p=c.to_numpy(); up=True; hi=lo=p[0]; hd=ld=c.index[0]; ev=[]
for t,v in zip(c.index,p):
    if up:
        if v>hi: hi,hd=v,t
        elif v<=hi*.8: up=False; lo,ld=v,t
    else:
        if v<lo: lo,ld=v,t
        elif v>=lo*1.2: ev.append((hd.date().isoformat(),ld.date().isoformat(),round(lo/hi-1,2))); up=True; hi,hd=v,t
print('bears by 20/20 rule',len(ev),'open now:',not up); print(ev)
