import csv,json,os,glob,datetime as dt
base=os.path.expanduser('~/Library/Application Support/Argus/prices')
folder=sorted(d for d in glob.glob(base+'/*') if os.path.exists(d+'/SPY.csv'))[-1]
R=list(csv.DictReader(open(folder+'/SPY.csv')))
D=[r['Date'][:10] for r in R]; C=[float(r['Close']) for r in R]; DV=[float(r['Dividends'] or 0) for r in R]
ret=[0]+[(C[i]+DV[i])/C[i-1]-1 for i in range(1,len(R))]
j=json.load(open('/Users/kyle-osx/developer/project/argus-brainstorm/spike/data.json'))
cash=dict(zip(j['dates'],j['cash']))
TR=[1.0]
for i in range(1,len(R)): TR.append(TR[-1]*(1+ret[i]))
S=[('2008','2007-04-09','2012-08-31'),('2015-16','2014-11-20','2016-12-30'),('2018','2018-03-20','2019-10-31'),('2020','2019-08-19','2020-12-31'),('2022','2021-07-01','2024-01-31')]
G=[5,10,15,20,25,30]
def rng(a,b): 
    i=next(k for k,d in enumerate(D) if d>=a); e=max(k for k,d in enumerate(D) if d<=b); return i,e
def dd(v):
    p=v[0];w=0
    for x in v: p=max(p,x); w=max(w,1-x/p)
    return w
def sim(sn,bn,a,b,sig='price',lag=1,cost=.0005,entry=False,cashon=True,eps=1e-12,endcost=False):
    i0,i1=rng(a,b); s=C if sig=='price' else TR
    inv=True; v=1-(cost if entry else 0); V=[v]; ref=s[i0]; pend=None; trades=[]
    for i in range(i0+1,i1+1):
        v*= (1+ret[i]) if inv else (1+(cash.get(D[i],0) if cashon else 0))
        if pend is not None and i>=pend[0]:
            inv=pend[1]; v*=1-cost; trades.append((D[i],'buy' if inv else 'sell',i)); pend=None
            ref=s[i]   # new high/low starts at trade close
        V.append(v)
        if pend is None:
            if inv:
                ref=max(ref,s[i])
                if s[i]<=ref*(1-sn/100)+eps:
                    pend=(i+lag,False); ref=s[i]
                    if lag==0: inv=False; v*=1-cost; V[-1]=v; trades.append((D[i],'sell',i)); pend=None
            else:
                ref=min(ref,s[i])
                if s[i]>=ref*(1+bn/100)-eps:
                    pend=(i+lag,True); ref=s[i]
                    if lag==0: inv=True; v*=1-cost; V[-1]=v; trades.append((D[i],'buy',i)); pend=None
        else:
            # between decision and trade, track extreme of new side
            ref=max(ref,s[i]) if pend[1] else min(ref,s[i])
    if lag==0: pass
    return V,trades
def sim2(sn,bn,a,b,reset='decision',**k):
    s=C if k.get('sig','price')=='price' else TR
    if reset=='decision': return sim(sn,bn,a,b,**k)
    # high/low counted from trade day
    i0,i1=rng(a,b); inv=True; v=1; V=[1]; ref=s[i0]; pend=None; tr=[]
    for i in range(i0+1,i1+1):
        v*=(1+ret[i]) if inv else (1+cash.get(D[i],0))
        traded=False
        if pend is not None:
            inv=pend; pend=None; v*=.9995; ref=s[i]; tr.append((D[i],inv,i))
        V.append(v)
        ref=max(ref,s[i]) if inv else min(ref,s[i])
        if inv and s[i]<=ref*(1-sn/100)+1e-12: pend=False
        elif not inv and s[i]>=ref*(1+bn/100)-1e-12: pend=True
    return V,tr
def hold(a,b):
    i0,i1=rng(a,b); return [TR[i]/TR[i0] for i in range(i0,i1+1)]
def outcome(V,H,lim=20,margin=2,rel=False):
    f=dd(V)*100>lim
    b=((V[-1]/H[-1]-1)*100 < -margin) if rel else ((V[-1]-H[-1])*100 < -margin)
    return 'both' if f and b else 'far' if f else 'behind' if b else 'holds'
def grid(S=S,lim=20,margin=2,rel=False,**k):
    O={}
    for n,a,b in S:
        H=hold(a,b)
        for s in G:
            for bb in G:
                V,_=sim2(s,bb,a,b,**k); O[(s,bb,n)]=outcome(V,H,lim,margin,rel)
    return O
def summ(O,S=S):
    cnt={(s,b):sum(O[(s,b,n)]=='holds' for n,_,_ in S) for s in G for b in G}
    m=max(cnt.values())
    c20={t:sum(O[(s,b,'2020')]==t for s in G for b in G) for t in ['holds','far','behind','both']}
    return dict(max=m,best=[k for k in cnt if cnt[k]==m],n5=sum(v==5 for v in cnt.values()),c2020=c20,
      r2020=[O[(20,20,n)] for n,_,_ in S],r1020=[O[(10,20,n)] for n,_,_ in S])
if __name__=='__main__':
    print('data',folder[-22:],D[-1])
    for n,a,b in S: print(n,'hold worst %.3f end %.3f'%(dd(hold(a,b))*100,(hold(a,b)[-1]-1)*100))
    def rows(S_=S,lim=20,margin=2,**k):
        k.setdefault('sig','tr'); O=grid(S=S_,lim=lim,margin=margin,**k); x=summ(O,S_); return O,x
    B,x=rows(); print('BASE',x)
    from collections import Counter
    cnt={(p,q):sum(B[(p,q,n)]=='holds' for n,_,_ in S) for p in G for q in G}; print(Counter(cnt.values()))
    print('per stretch holds',{n:sum(B[(p,q,n)]=='holds' for p in G for q in G) for n,_,_ in S})
    for r in [(20,20),(10,20)]:
        for n,a,b in S:
            V,t=sim(*r,a,b,sig='tr'); i0,_=rng(a,b)
            f=next((z for z in t if z[1]=='sell'),None)
            print(r,n,'dd %.2f diff %.2f'%(dd(V)*100,(V[-1]-hold(a,b)[-1])*100),B[r+(n,)],[(z[0],z[1]) for z in t],'pre-sale fall %.2f'%(dd(V[:f[2]-i0+1])*100) if f else '')
    def show(name,O,x): 
        ch=[k for k in O if O[k]!=B[k]]; print(name,'changed',len(ch),'max',x['max'],'best',x['best'] if len(x['best'])<8 else len(x['best']),'n5',x['n5'],x['c2020'],'20/20',x['r2020'],'10/20',x['r1020'])
    for name,k in [('price signal',dict(sig='price')),('trade-day reset',dict(reset='trade')),('same close',dict(lag=0)),('entry cost',dict(entry=True)),('no cash',dict(cashon=False)),('relative margin',dict(rel=True))]:
        show(name,*rows(**k))
    for l in [15,18,19,21,22,25]: show('lim%d'%l,*rows(lim=l))
    for m in [0,1,3,5]: show('margin%d'%m,*rows(margin=m))
    def shift(d,m):
        x=dt.date.fromisoformat(d); t=x.month-1+m; return dt.date(x.year+t//12,t%12+1,min(x.day,28)).isoformat()
    for m in [-1,1]:
        S2=[(n,shift(a,m),b) for n,a,b in S]; show('start all %+d'%m,*rows(S2))
        for i,(n,a,b) in enumerate(S):
            S3=list(S); S3[i]=(n,shift(a,m),b); show('  only %s %+d'%(n,m),*rows(S3))
