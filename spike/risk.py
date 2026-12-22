"""Throwaway: how each strategy did over every 10-year run. The risk labels come from here."""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = json.loads(Path(__file__).with_name("data.json").read_text()); days = pd.DatetimeIndex(D["dates"])
R = pd.DataFrame(D["ret"], days); R["cash"] = D["cash"]; rows = []
first = R.groupby(days.to_period("M")).head(1).index
for a in first:
    b = a + pd.DateOffset(years=10)
    if b > days[-1]: break
    g = (1 + R[a:b].iloc[1:]).cumprod().to_numpy(); g = np.vstack([np.ones(g.shape[1]), g])
    rows.append(((g / np.maximum.accumulate(g) - 1).min(0), g[-1]))
f, m = (np.array([r[i] for r in rows]) for i in (0, 1))
print(len(rows), "runs. Typical = middle run")
print(pd.DataFrame({"typical worst fall": np.median(f, 0).round(3), "deepest": f.min(0).round(3), "typical $50k": (np.median(m, 0) * 50000).round(-2), "worst $50k": (m.min(0) * 50000).round(-2), "best $50k": (m.max(0) * 50000).round(-2)}, R.columns).to_string())
