import json,time
from concurrent.futures import ThreadPoolExecutor
import yfinance as yf, pandas as pd, numpy as np
from argus import data
from argus.strategy import find
from argus.walk import simulate
from argus.report import balance
def facts(t):
    a=time.time(); x=yf.Ticker(t); i=x.info; b=time.time(); out=[f"== {t} {i.get('quoteType')} info {b-a:.1f}s cur {i.get('currency')}/{i.get('financialCurrency')} PE {i.get('trailingPE')} EPS {i.get('trailingEps')} yield {i.get('dividendYield')} pay {i.get('payoutRatio')} debt {i.get('totalDebt')} fcf {i.get('freeCashflow')} margin {i.get('profitMargins')} fee {i.get('netExpenseRatio')} cat {i.get('category')} next {i.get('earningsTimestampStart')} ind {i.get('industry')}"]
    try:
        s=x.income_stmt; c=time.time(); h=x.history(period="6y",auto_adjust=False).Close; h.index=h.index.tz_localize(None)
        for k in s.columns[:5]:
            g=lambda n: s.loc[n,k] if n in s.index else None
            e=g("Diluted EPS"); p=h[:k]; out.append(f"  {k.date()} sales {g('Total Revenue')} profit {g('Net Income')} eps {e} price {p.iloc[-1] if len(p) else None:.4g} pe {p.iloc[-1]/e if e and len(p) else None}")
        out.append(f"  statements {c-b:.1f}s")
    except Exception as e: out.append("  "+repr(e)[:150])
    return "\n".join(out)
with ThreadPoolExecutor(4) as p: print("\n".join(p.map(facts,["NVDA","TSLA","1155.KL","U11.SI","TSM","SPY","GLD","GC=F","RIVN"])))
S={s.id:s for s in find()[0]}
for t in ["AAPL","^GSPC"]:
    a=time.time(); p=data.get(t,data.saved_only); df=data.adjust(p.frame); idx=df.index[2*p.market.days:]; print(t,"load",round(time.time()-a,3))
    for i,v in [("breakout",(110,10)),("steady_risk",.2),("moving_average_cross",(50,200))]:
        a=time.time(); sim=simulate(df,S[i].position(df,v).reindex(idx),p.market.cost); j=json.dumps(balance(sim.returns)); print("  ",i,f"{(time.time()-a)*1e3:.0f} ms, {len(j)//1024} KB")
