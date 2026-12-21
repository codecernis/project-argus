"""Made-up prices, and a data folder that is never Kyle's."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd


def raw(days=900, start="2020-01-01", freq="B", seed=1, drift=0.0004):
    """Prices as Yahoo gives them, on business days or every day."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, days)))
    open_ = close * np.exp(rng.normal(0, 0.003, days))
    df = pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) * 1.004, "Low": np.minimum(open_, close) * 0.996,
        "Close": close, "Volume": rng.integers(1e6, 5e6, days).astype(float),
        "Dividends": 0.0, "Splits": 0.0,
    }, index=pd.date_range(start, periods=days, freq=freq, name="Date"))
    return df


class Home(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        old = os.environ.get("ARGUS_HOME")
        os.environ["ARGUS_HOME"] = folder.name
        self.addCleanup(lambda: os.environ.pop("ARGUS_HOME") if old is None else os.environ.update(ARGUS_HOME=old))
