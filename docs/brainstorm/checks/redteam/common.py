"""Shared data, strategies, engine. Decide at close t, trade at close t+1, first earned return t+2."""
import yfinance as yf, pandas as pd, numpy as np
COST=0.0002
def px(t):
    c=yf.Ticker(t).history(period='max',auto_adjust=False).Close.dropna()
    c.index=c.index.tz_localize(None).normalize(); return c[~c.index.duplicated()]
def load(income=False):
    c=px('^GSPC'); r=c.pct_change().fillna(0).to_numpy(); days=np.r_[0,np.diff(c.index).astype('timedelta64[D]').astype(int)]
    div=np.zeros(len(c)); rf=np.zeros(len(c))
    if income: # ROUGH, from memory, sensitivity only: average dividend yield / T-bill rate by period
        y=c.index.year
        for a,b,d in [(1927,1939,.055),(1940,1949,.058),(1950,1959,.050),(1960,1969,.033),(1970,1979,.041),(1980,1987,.043),(1988,1999,.026),(2000,2009,.018),(2010,2030,.018)]: div[(y>=a)&(y<=b)]=d
        for a,b,d in [(1927,1929,.040),(1930,1933,.015),(1934,1941,.002),(1942,1947,.004),(1948,1953,.014),(1954,1959,.022)]: rf[(y>=a)&(y<=b)]=d
        irx=px('^IRX').reindex(c.index).ffill().shift(1).to_numpy()/100; k=y>=1960; rf[k]=np.nan_to_num(irx[k],nan=.03)
        div=div*days/365; rf=rf*days/365
    return c,r,div,rf
def signals(c,r):
    r=pd.Series(r,c.index)
    return {'hold':pd.Series(1.,c.index),'ma':(c.rolling(50).mean()>c.rolling(200).mean()).astype(float),
     'mom':(c>c.shift(252)).astype(float),'vol':(.15/(r.rolling(20).std()*252**.5)).clip(upper=1).fillna(0)}
def streams(c,r,div,rf):
    out={}
    for k,s in signals(c,r).items():
        s=s.to_numpy(); e=np.r_[0,0,s[:-2]]; e[0:2]=0; tr=np.abs(np.diff(np.r_[0,s[:-1]],prepend=0))
        out[k]=e*(r+div)+(1-e)*rf-tr*COST
    out['mix3']=(out['ma']+out['mom']+out['vol'])/3
    return out
def windows(idx,years=10,first=260):
    """list of (i0,i1): portfolio starts at close i0, earns i0+1..i1"""
    W=[]
    for a in pd.date_range(idx[first],idx[-1],freq='MS'):
        b=a+pd.DateOffset(years=years)
        if b>idx[-1]: break
        W.append((idx.searchsorted(a),idx.searchsorted(b,side='right')-1,a))
    return W
def mat(x,W,fill=0.):
    n=max(b-a for a,b,_ in W); M=np.full((n,len(W)),fill)
    for j,(a,b,_) in enumerate(W): M[:b-a,j]=x[a+1:b+1]
    return M
def maxdd(R):
    g=np.vstack([np.ones(R.shape[1]),np.cumprod(1+R,0)]); return (g/np.maximum.accumulate(g,0)-1).min(0),g[-1]
def qend(idx):
    q=idx.quarter.to_numpy(); return np.r_[q[1:]!=q[:-1],False]
def run(S,F,P,Q,L,w0,beh,trig=.10):
    """S sleeve returns, F cash returns, P index price path (last value held), Q quarter-end flags, L live mask. All (days,runs)."""
    T,N=S.shape; w=np.full(N,float(w0)); A=w.copy(); C=1-w; pend=np.zeros(N,bool)
    ref=np.ones(N); pk=np.ones(N); dd=np.zeros(N); armed=np.ones(N,bool); out=np.zeros(N,bool); pauses=np.zeros(N,int)
    sale=np.zeros(N); low=np.zeros(N); high=P[0].copy(); target=np.zeros(N)
    for t in range(T):
        A=A*(1+S[t]); C=C*(1+F[t]); V=A+C
        if pend.any():
            n=np.where(pend,w*V,A); V=V-np.abs(n-A)*COST; A=np.where(pend,w*V,A); C=V-A; pend[:]=False
        pk=np.maximum(pk,V); dd=np.minimum(dd,V/pk-1); high=np.maximum(high,P[t]); low=np.minimum(low,P[t])
        armed|=(V>=ref)&~out; ref=np.maximum(ref,V)
        f=armed&~out&(V<=ref*(1-trig))&L[t]; pauses+=f; armed&=~f
        q=Q[t]&L[t]; pend|=q
        if beh!='nothing' and f.any():
            out|=f; low=np.where(f,P[t],low); target=np.where(f,high,target); pend|=f
            w=np.where(f,{'sell_fast':0,'sell_late':0,'halve':w0/2,'halve_forever':w0/2,'buy':1.}[beh],w)
        back=out&q&~f&((P[t]>=low*1.2) if beh=='sell_fast' else (P[t]>=target))
        if beh=='halve_forever': back[:]=False
        if back.any(): w=np.where(back,w0,w); out&=~back; armed|=back; ref=np.where(back,V,ref)
    return dd,V,pauses
def setup(income=False):
    c,r,div,rf=load(income); st=streams(c,r,div,rf); W=windows(c.index)
    P=mat(c.to_numpy(),W,np.nan); P=pd.DataFrame(P).ffill().to_numpy()
    return c,r,rf,st,W,dict(F=mat(rf,W),P=P,Q=mat(qend(c.index).astype(float),W)>0,L=mat(np.ones(len(c)),W)>0)
