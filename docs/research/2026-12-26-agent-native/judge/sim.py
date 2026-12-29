import numpy as np
D=252; BL=63
KIND=np.repeat(np.arange(6),8); HID=np.arange(48)%3==0   # 48 tickers, 6 kinds, 16 hidden
def latent(rng,T,g,k,half=None):
    """T x 48 unit normals, corr g across kinds, k within; optional AR(1) half-life in days"""
    a=0 if half is None else .5**(1/half)
    def ar(n):
        e=rng.standard_normal((T,n)).astype(np.float32)
        if a:
            e[1:]*=np.sqrt(1-a*a)
            for t in range(1,T): e[t]+=a*e[t-1]
        return e
    return np.sqrt(g)*ar(1)+np.sqrt(k-g)*ar(6)[:,KIND]+np.sqrt(1-k)*ar(48)
def shocks(rng,T,g,k):
    z=latent(rng,T,g,k)*np.sqrt(3/ rng.chisquare(5,(T,1))).astype(np.float32)  # joint fat tails t5, unit var
    v=np.exp(.4*latent(rng,T,.4,.6,60)-.16)  # volatility, sd .4 log, 60d half-life
    return z,v
def shuffle_z(h,r,rng,n=2000):
    """joint 3-month block shuffle; returns real mean Sharpe, copies' mean Sharpes (annual)"""
    B=len(h)//BL; N=h.shape[1]; H=h[:B*BL].reshape(B,BL,N); R=r[:B*BL].reshape(B,BL,N)
    G=np.einsum('ibn,jbn->nij',H,R,optimize=True); G2=np.einsum('ibn,jbn->nij',H*H,R*R,optimize=True)
    P=np.argsort(rng.random((n,B)),1); P=np.vstack([np.arange(B),P]); J=np.arange(B)
    m=G[:,P,J].sum(2)/(B*BL); s=G2[:,P,J].sum(2)/(B*BL)
    sr=(m/np.sqrt(np.maximum(s-m*m,1e-12))).mean(0)*D**.5
    return sr[0],sr[1:]
def sharpe(x): return x.mean(0)/x.std(0)*D**.5
