from common import *
import common
c,r,div,rf=load(); W=windows(c.index)
n=pd.Series(1,c.index).groupby(c.index.year).sum(); print('trading days/yr 1929-51',n.loc[1929:1951].mean().round(0),'1953-2025',n.loc[1953:2025].mean().round(0))
for bp in(2,10,25,50):
    common.COST=bp/1e4; st=streams(c,r,div,rf); h=maxdd(mat(st['hold'],W)); print('cost bp',bp,{k:((maxdd(mat(st[k],W))[1]>h[1]).mean().round(2)) for k in('ma','mom','vol')})
common.COST=.0002
# 100% cash against other fixed plans under "limit first, money second" (both inside: more money; both outside: smaller fall)
def beats(a,b,l):
    ia,ib=a[0]>=-l,b[0]>=-l; return np.where(ia&ib,a[1]>b[1],np.where(ia|ib,ia,a[0]>b[0])).mean().round(2)
for inc in(False,True):
    _,r_,rf_,st,W,K=setup(inc); go=lambda p,w:run(mat(st[p],W),K['F'],K['P'],K['Q'],K['L'],w,'nothing')[:2]; cash=go('hold',0)
    P={'hold100':go('hold',1),'hold70':go('hold',.7),'hold50':go('hold',.5),'hold30':go('hold',.3),'mix70':go('mix3',.7)}
    print('income' if inc else 'price only','cash wins: 20% limit',{k:beats(cash,v,.2) for k,v in P.items()},'30% limit',{k:beats(cash,v,.3) for k,v in P.items()})
    for goal in(.01,.02,.03):
        t=cash[1]*(1+goal)**10; print('  goal cash +',goal,'kept20&goal',{k:((v[0]>=-.2)&(v[1]>=t)).mean().round(2) for k,v in dict(cash=cash,**P).items()},'kept30&goal',{k:((v[0]>=-.3)&(v[1]>=t)).mean().round(2) for k,v in dict(cash=cash,**P).items()})
# does "buy more / do nothing" survive outside the US? Nikkei 225, price only
c=px('^N225'); r=c.pct_change().fillna(0).to_numpy(); W=windows(c.index); P=pd.DataFrame(mat(c.to_numpy(),W,np.nan)).ffill().to_numpy(); Z=mat(np.zeros(len(c)),W); Q=mat(qend(c.index).astype(float),W)>0; L=mat(np.ones(len(c)),W)>0; S=mat(r,W)
yr=np.array([a.year for *_,a in W]); print('Nikkei',c.index[0].date(),len(W),'runs')
X={b:run(S,Z,P,Q,L,.7,b) for b in('nothing','sell_fast','sell_late','halve','buy')}
for b,(d,g,_) in X.items(): print(' ',b,'median x',np.median(g).round(2),'median fall',np.median(d).round(2),'more money than nothing',(g>X['nothing'][1]+1e-9).mean().round(2),'| starts 1985-2000: x',np.median(g[(yr>=1985)&(yr<=2000)]).round(2),'more money',(g>X['nothing'][1]+1e-9)[(yr>=1985)&(yr<=2000)].mean().round(2))
