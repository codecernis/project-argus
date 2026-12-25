import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from argus import data, lookahead
from argus.strategy import Strategy, find
from argus.walk import simulate, walk_forward
from argus.score import measures, luck

HERE = Path(__file__).parent
TICKERS = ["1155.KL","AAPL","BZ=F","HOGS.L","MP","MU","NVDA","SPY","TSLA","U11.SI","USO","ZS=F","^GSPC"]

class Monthly(Strategy):        # as in docs/research/2026-12-25-sidebar
    id, name, description, settings = "monthly_trend", "Monthly trend", "x", [10]
    def position(self, p, s):
        c = p.Close; new = pd.Series(c.index.month, index=c.index).diff().fillna(0) != 0
        m = pd.Series(np.nan, index=c.index); on = (c > c.rolling(s * (30 if len(c[c.index.dayofweek > 4]) > .1*len(c) else 21)).mean()).astype(float); m[new] = on[new]
        return m.ffill().fillna(0.0)
    holding = cash = label = lambda self, s: str(s)

def one(t):
    p = data.get(t, data.saved_only); df = data.adjust(p.frame); m = p.market
    idx = df.index[2 * m.days:]
    hold = simulate(df, pd.Series(1.0, index=idx), m.cost)
    old = find()[0] + [Monthly()]
    new, broken = find(HERE / "strategies"); assert not broken, broken
    rows, rets = [], {"Just holding": hold.returns}
    h = measures(hold.returns, m.days)
    for kind, s in [("old", s) for s in old] + [("new", s) for s in new]:
        sim = simulate(df, walk_forward(df, s, m)[0].position, m.cost)
        g = measures(sim.returns, m.days); rets[s.name] = sim.returns
        leak = None
        if kind == "new":
            leak = lookahead.leak(df, s, m) or "ok"
        rows.append(dict(ticker=t, kind=kind, name=s.name, **g, hrisk=h["risk"], hmoney=h["money"], hdrop=h["drop"],
                         luck=luck(df, sim, m), invested=float(sim.held.mean()), trades=sim.trades / (len(sim.held) / m.days), leak=leak))
    planted = lookahead.leak(df, lookahead.Planted(), m) is not None
    return rows, pd.DataFrame(rets).corr(), planted, str(df.index[-1].date()), p.notes

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(one, TICKERS))
    r = pd.DataFrame([x for o in out for x in o[0]])
    r.to_csv(HERE / "results.csv", index=False)
    print("planted cheat caught on", sum(o[2] for o in out), "of", len(out))
    r["b_risk"] = r.risk > r.hrisk; r["b_money"] = r.money > r.hmoney; r["lucky"] = r.luck > .95
    r["beats"] = r.b_risk & (r.money > 0) & r.lucky
    r["shallower"] = r["drop"] > r.hdrop
    g = r.groupby(["kind","name"], sort=False)
    t = g[["b_risk","b_money","lucky","beats","shallower"]].sum()
    t["scored"] = g.luck.count(); t[["risk","invested","trades"]] = g[["risk","invested","trades"]].mean().round(2)
    t["mluck"] = g.luck.mean().round(2)
    t["leak"] = g.leak.apply(lambda s: "-" if s.isna().all() else f"{(s=='ok').sum()}/{len(s)} ok")
    print(t.to_string())
    for k in ["old","new"]:
        x = r[r.kind==k]; print(k, "results", x.luck.count(), "over95", int(x.lucky.sum()), "chance", round(.05*x.luck.count(),1), "beats", int(x.beats.sum()))
    for x in r[r.leak.notna() & (r.leak!="ok")].itertuples(): print("LEAK", x.name, x.ticker, x.leak)
    C = sum(o[1] for o in out) / len(out); C.round(2).to_csv(HERE / "correlations.csv")
    olds = ["Breakout","Buy the dip","Momentum","Moving average cross","Steady risk","Monthly trend","Just holding"]
    news = [n for n in r[r.kind=="new"].name.unique()]
    print(C.loc[news, olds].round(2).to_string()); print(C.loc[news, news].round(2).to_string())
    print(C.loc[olds[:-1], olds].round(2).to_string())
    for o, tk in zip(out, TICKERS): print(tk, o[3], o[4][:3])
