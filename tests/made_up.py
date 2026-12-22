"""Made-up prices, already adjusted, on business days or every day."""
import numpy as np
import pandas as pd


def prices(days=900, start="2020-01-01", freq="B", seed=1, drift=0.0004):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, days)))
    open_ = close * np.exp(rng.normal(0, 0.003, days))
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) * 1.004, "Low": np.minimum(open_, close) * 0.996,
        "Close": close, "Volume": rng.integers(1e6, 5e6, days).astype(float),
    }, index=pd.date_range(start, periods=days, freq=freq, name="Date"))
