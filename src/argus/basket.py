"""The varied tickers Argus always collects."""
OPEN = (
    "AAPL", "XOM", "JPM", "KO", "F",
    "1155.KL", "7203.T", "SHEL.L", "D05.SI", "BHP.AX",
    "SPY", "QQQ", "EEM", "TLT", "VNQ",
    "GLD", "USO", "DBC", "UNG", "DBA",
    "BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "DOGE-USD", "BNB-USD",
    "EURUSD=X", "JPY=X", "GBPUSD=X", "MYR=X", "AUDUSD=X", "CHF=X",
)
# For the judge. No agent sees them, or a strategy could be fitted to its own exam.
RESERVED = (
    "INTC", "PFE", "CAT", "0005.HK", "SIE.DE", "5347.KL", "IWM", "EFA", "LQD",
    "SLV", "CPER", "PPLT", "XLM-USD", "ADA-USD", "CAD=X", "SGD=X",
)
CONTEXT = ("^GSPC", "^VIX", "^IRX", "^TNX", "DX-Y.NYB", "CL=F", "GC=F")
