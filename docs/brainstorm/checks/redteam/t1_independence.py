from common import *
rng=np.random.default_rng(1)
c,r,div,rf=load(); st=streams(c,r,div,rf); W=windows(c.index); n=len(W)
print('years',(c.index[-1]-c.index[260]).days/365.25,'non-overlapping 10y',(c.index[-1]-c.index[260]).days/3652.5)
D={k:maxdd(mat(st[k],W)) for k in st}; H=D['hold']
def ess(x):
    x=x-x.mean(); v=(x*x).mean(); s=1.
    for L in range(1,120): s+=2*(1-L/n)*(x[L:]*x[:-L]).mean()/v*1.0
    return n/max(s,1)
for k in('ma','mom','vol'):
    for nm,w in(('money',D[k][1]>H[1]),('fall',D[k][0]>H[0])):
        w=w.astype(float); sub=[w[o::120] for o in range(120)]; cnt=[s[:8].sum() for s in sub]
        flips=int((np.diff(w)!=0).sum())
        print(k,nm,'overlap share',w.mean().round(3),'separate-run count of 8: min/med/max',min(cnt),np.median(cnt),max(cnt),'streaks',flips+1,'ESS(120 lag)',round(ess(w),1))
print('ESS of hold worst fall',round(ess(H[0]),1),'log money',round(ess(np.log(H[1])),1),'of',n)
# placebo: rotate the MA signal in time (same time invested/persistence, no information) v a constant mix of same average exposure
s=signals(c,r)
for k in('ma','mom','vol'):
    e=s[k].shift(2).fillna(0).to_numpy(); b=e[260:].mean(); mixd,mixg=maxdd(mat(b*r,W))
    rd,rg=maxdd(mat(e*r,W)); real=((rg>H[1]).mean(),(rd>H[0]).mean(),(rg>mixg).mean(),(rd>mixd).mean()); X=[]
    for z in range(400):
        q=np.roll(e,rng.integers(500,len(e)-500)); d,g=maxdd(mat(q*r,W)); X.append(((g>H[1]).mean(),(d>H[0]).mean(),(g>mixg).mean(),(d>mixd).mean()))
    X=np.array(X); print(k,'avg invested',round(b,2),'\n  cols: money>hold, fall<hold, money>const mix, fall<const mix'); print('  real      ',np.round(real,2)); print('  placebo 5/50/95',np.round(np.percentile(X,[5,50,95],axis=0),2).tolist(),'p(placebo>=real)',np.round((X>=np.array(real)).mean(0),3))
# how quickly does he exhaust the crashes
B=[('1929-09','1932-06'),('1937-03','1942-04'),('1946-05','1949-06'),('1956-08','1957-10'),('1961-12','1962-06'),('1966-02','1966-10'),('1968-11','1970-05'),('1973-01','1974-10'),('1980-11','1982-08'),('1987-08','1987-12'),('2000-03','2002-10'),('2007-10','2009-03'),('2020-02','2020-03'),('2022-01','2022-10')]
M=np.array([[a<=pd.Timestamp(x)+pd.Timedelta(days=32) and pd.Timestamp(y)<=a+pd.DateOffset(years=10) for x,y in B] for _,_,a in W])
for k in(3,5,10,15,20): print('runs',k,'mean distinct of 14 crashes seen whole',np.mean([M[rng.integers(0,n,k)].any(0).sum() for _ in range(2000)]).round(1))
