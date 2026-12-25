import math, time, sys, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist
import yfinance as yf
N=NormalDist()
def bs(s,k,t,r,q,v,c):
    d1=(math.log(s/k)+(r-q+v*v/2)*t)/(v*t**.5); d2=d1-v*t**.5; w=1 if c else -1
    return w*(s*math.exp(-q*t)*N.cdf(w*d1)-k*math.exp(-r*t)*N.cdf(w*d2)), d1, d2
def iv(p,*a):
    s,k,t,r,q,c=a; lo,hi=.01,5
    for _ in range(60):
        m=(lo+hi)/2
        if bs(s,k,t,r,q,m,c)[0]<p: lo=m
        else: hi=m
    return m
def one(tk):
    out=[]; T=yf.Ticker(tk); a=time.time(); e=T.options; today=dt.date(2026,12,24)
    e=min(e,key=lambda x:abs((dt.date.fromisoformat(x)-today).days-35)); ch=T.option_chain(e); took=time.time()-a
    s=ch.underlying["regularMarketPrice"]; q=(ch.underlying.get("trailingAnnualDividendYield") or 0); r=.0433
    days=(dt.date.fromisoformat(e)-today).days; t=days/365
    out.append(f"{tk} {e} {days}d spot {s} q {q:.4f} fetch {took:.1f}s")
    for c,d in ((True,ch.calls),(False,ch.puts)):
        x=d.iloc[(d.strike-s).abs().argmin()]; mid=(x.bid+x.ask)/2
        if mid<=0: out.append("  no quote"); continue
        v=iv(mid,s,x.strike,t,r,q,c); _,d1,d2=bs(s,x.strike,t,r,q,v,c); w=1 if c else -1
        pdf=N.pdf(d1); th=(-s*pdf*v*math.exp(-q*t)/(2*t**.5)-w*r*x.strike*math.exp(-r*t)*N.cdf(w*d2)+w*q*s*math.exp(-q*t)*N.cdf(w*d1))/365
        out.append(f"  {'call' if c else 'put '} K{x.strike} mid {mid:.2f} spread {(x.ask-x.bid)/mid:.0%} IV {v:.1%} yahoo {x.impliedVolatility:.1%} delta {w*math.exp(-q*t)*N.cdf(w*d1):+.2f} gamma {pdf*math.exp(-q*t)/(s*v*t**.5):.4f} theta {th:.3f}/day vega {s*math.exp(-q*t)*pdf*t**.5/100:.3f}/pt")
    return "\n".join(out)
def safe(t):
    try: return one(t)
    except Exception as x: return f"{t} ERR {x!r}"[:200]
with ThreadPoolExecutor(4) as p: print("\n".join(p.map(safe,["AAPL","NVDA","SPY","MP","USO","TSLA"])))
