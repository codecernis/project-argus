from common import *
import sys
inc='income' in sys.argv; c,r,rf,st,W,K=setup(inc); print('INCOME' if inc else 'PRICE ONLY')
def episodes(g):
    """pause at -10% from peak, re-armed at a new high -> list of (deepest before new high, recovered?)"""
    out=[];pk=1.;arm=True;lo=0
    for v in g:
        if v>=pk:
            if not arm: out.append((lo,True)); arm=True
            pk=v
        d=v/pk-1
        if arm and d<=-.10: arm=False; lo=d
        elif not arm: lo=min(lo,d)
    if not arm: out.append((lo,False))
    return out
def steps(g): # alternative rule: also fires on each further 10% fall from the last pause
    n=0;ref=1.;pk=1.
    for v in g:
        if v>=pk: pk=ref=v
        if v<=ref*.9: n+=1; ref=v
    return n
for plan,w0 in(('hold',1),('hold',.7),('hold',.5),('hold',.3),('mix3',1),('mix3',.7),('ma',1)):
    S=mat(st[plan],W); G=np.cumprod(1+w0*S+(1-w0)*K['F'],0); E=[episodes(G[:,j]) for j in range(G.shape[1])]
    n=np.array([len(e) for e in E]); a=[x for e in E for x in e]; done=[x for x in a if x[1] or x[0]<=-.2]
    x=st[plan]*w0+rf*(1-w0); full=episodes(np.cumprod(1+x[260:]))
    print(f'{plan} {w0:.0%}: pauses/run mean {n.mean():.1f} median {np.median(n):.0f} max {n.max()} none {(n==0).mean():.0%} | never reached -20% (settled) {np.mean([x[0]>-.2 for x in done]):.0%}, never -15% {np.mean([x[0]>-.15 for x in done]):.0%} | step rule/run {np.mean([steps(G[:,j]) for j in range(0,G.shape[1],6)]):.1f} | whole history: {len(full)} pauses, {sum(z[0]>-.2 for z in full)} stopped short of -20%')
