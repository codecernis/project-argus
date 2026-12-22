"""Rebuild whole 97-year histories from shuffled blocks; where does the ONE real history sit among them?"""
from common import *
import sys
c,r,div,rf=load(); W=windows(c.index); z0=np.zeros(len(c)); L=int(sys.argv[1]); N=150
def one(x):
    p=pd.Series(100*np.cumprod(1+x),c.index); H=mat(x,W); h=maxdd(H); o=[(h[0]<-.3).mean(),np.median(h[0])]
    for k,s in signals(p,x).items():
        if k=='hold': continue
        e=s.shift(2).fillna(0).to_numpy(); a=maxdd(mat(e*x,W)); b=maxdd(H*e[260:].mean()); o+=[(a[1]>h[1]).mean(),(a[0]>b[0]).mean(),(a[1]>b[1]).mean()]
    return o
real=np.array(one(r)); rng=np.random.default_rng(L); X=[]
for _ in range(N):
    s=rng.integers(1,len(r)-L,len(r)//L+1); X.append(one(np.concatenate([r[a:a+L] for a in s])[:len(r)]))
X=np.array(X); names=['>30%','med fall']+[k+m for k in('ma','mom','vol') for m in(' $>hold',' fall<mix',' $>mix')]
print('block',L)
for i,n in enumerate(names): print(f'  {n:14s} real {real[i]:+.2f} remix 5/50/95 {np.round(np.percentile(X[:,i],[5,50,95]),2)} share of remixes >= real {(X[:,i]>=real[i]).mean():.2f}')
