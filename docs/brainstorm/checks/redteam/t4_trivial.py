from common import *
import sys
inc='income' in sys.argv; c,r,rf,st,W,K=setup(inc); print('INCOME' if inc else 'PRICE ONLY')
def go(p,w): return run(mat(st[p],W),K['F'],K['P'],K['Q'],K['L'],w,'nothing')[:2]
grid=np.round(np.arange(0,1.01,.05),2); H=[go('hold',w) for w in grid]; hd=np.array([h[0] for h in H]); hg=np.array([h[1] for h in H])
cashy=np.prod(1+K['F'],0); goal=1.03**10
print('stock share: kept 20% limit / 30% limit / median money / beat 3%-a-year goal & kept 20 / & kept 30')
for i in range(0,21,2): print(f'{grid[i]:.0%}',*(f'{x:.2f}' for x in((hd[i]>=-.2).mean(),(hd[i]>=-.3).mean(),np.median(hg[i]),((hd[i]>=-.2)&(hg[i]>=goal)).mean(),((hd[i]>=-.3)&(hg[i]>=goal)).mean())))
# FIX: compare money with the constant stock/cash mix that had the SAME worst fall in the same run
def edge(d,g): return np.array([g[j]/np.interp(-d[j],-hd[:,j],hg[:,j])-1 for j in range(len(g))])
print('\nmatched-fall edge (money v stock/cash mix with same worst fall): median, share>0, share>+2%')
T=[(f'hold {w:.0%}',go('hold',w)) for w in(.12,.33,.62,.87)]+[(f'{p} {w:.0%}',go(p,w)) for p in('ma','mom','vol','mix3') for w in(1,.7)]
for b in('sell_fast','sell_late','halve','buy'): T.append((b+' hold 70%',run(mat(st['hold'],W),K['F'],K['P'],K['Q'],K['L'],.7,b)[:2]))
for n,(d,g) in T:
    e=edge(d,g); print(f'  {n:20s} {np.median(e):+.1%} {(e>0).mean():.0%} {(e>.02).mean():.0%}  p10 {np.percentile(e,10):+.0%} p90 {np.percentile(e,90):+.0%} | kept 20%: {(d>=-.2).mean():.0%}, kept 20% and goal {((d>=-.2)&(g>=goal)).mean():.0%}, kept 30% and goal {((d>=-.3)&(g>=goal)).mean():.0%}')
