"""Finding a ticker: by name, or by browsing an exchange or a type. All of it comes from Yahoo."""
import functools
import json
import logging
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

YEARS = 5           # data.build turns away anything newer

ANY, EVERYTHING = "All exchanges", "Everything"
# What people call an exchange, and Yahoo's codes for it.
EXCHANGES = {
    "NYSE": ["NYQ", "PCX", "ASE"], "Nasdaq": ["NMS", "NGM", "NCM"], "Bursa Malaysia": ["KLS"], "Singapore": ["SES"],
    "Hong Kong": ["HKG"], "Tokyo": ["JPX"], "Shanghai": ["SHH"], "Shenzhen": ["SHZ"], "Korea": ["KSC", "KOE"],
    "Taiwan": ["TAI", "TWO"], "India NSE": ["NSI"], "India BSE": ["BSE"], "Indonesia": ["JKT"], "Thailand": ["SET"],
    "Australia": ["ASX"], "London": ["LSE"], "Germany": ["GER"], "Paris": ["PAR"], "Amsterdam": ["AMS"], "Milan": ["MIL"],
    "Madrid": ["MCE"], "Switzerland": ["EBS"], "Toronto": ["TOR"],
}
NAMES = {code: name for name, codes in EXCHANGES.items() for code in codes}
# Each type: Yahoo's name for it, and whether it trades on a stock exchange.
KINDS = {"Shares": ("equity", True), "Funds": ("etf", True), "Commodities": ("future", False),
         "Crypto": ("cryptocurrency", False), "Currencies": ("currency", False), "Indexes": ("index", False)}
WORDS = {"equity": "Shares", "etf": "Funds", "mutualfund": "Funds", "future": "Commodities",
         "cryptocurrency": "Crypto", "currency": "Currencies", "index": "Indexes"}
BROWSE = {
    "Commodities": [
        ("GLD", "Gold, as a fund"), ("SLV", "Silver, as a fund"), ("USO", "Crude oil, as a fund"), ("UNG", "Natural gas, as a fund"),
        ("CPER", "Copper, as a fund"), ("DBA", "Farm goods, as a fund"), ("DBC", "A mix of commodities, as a fund"),
        ("GC=F", "Gold futures"), ("SI=F", "Silver futures"), ("PL=F", "Platinum futures"), ("PA=F", "Palladium futures"),
        ("HG=F", "Copper futures"), ("CL=F", "Crude oil futures (US)"), ("BZ=F", "Crude oil futures (Brent)"), ("NG=F", "Natural gas futures"),
        ("ZC=F", "Corn futures"), ("ZW=F", "Wheat futures"), ("ZS=F", "Soybean futures"), ("KC=F", "Coffee futures"),
        ("SB=F", "Sugar futures"), ("CC=F", "Cocoa futures"), ("CT=F", "Cotton futures"), ("LE=F", "Cattle futures")],
    "Crypto": [
        ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"), ("XRP-USD", "XRP"), ("BNB-USD", "BNB"), ("SOL-USD", "Solana"),
        ("DOGE-USD", "Dogecoin"), ("ADA-USD", "Cardano"), ("TRX-USD", "TRON"), ("LINK-USD", "Chainlink"), ("LTC-USD", "Litecoin"),
        ("BCH-USD", "Bitcoin Cash"), ("XLM-USD", "Stellar")],
    "Currencies": [
        ("EURUSD=X", "Euro in US dollars"), ("GBPUSD=X", "British pound in US dollars"), ("JPY=X", "US dollar in Japanese yen"),
        ("MYR=X", "US dollar in Malaysian ringgit"), ("SGD=X", "US dollar in Singapore dollars"), ("SGDMYR=X", "Singapore dollar in Malaysian ringgit"),
        ("AUDUSD=X", "Australian dollar in US dollars"), ("CNY=X", "US dollar in Chinese yuan"), ("CHF=X", "US dollar in Swiss francs"),
        ("CAD=X", "US dollar in Canadian dollars"), ("INR=X", "US dollar in Indian rupees")],
    "Indexes": [
        ("^GSPC", "S&P 500"), ("^DJI", "Dow Jones"), ("^IXIC", "Nasdaq Composite"), ("^RUT", "Russell 2000, smaller US companies"),
        ("^KLSE", "FTSE Bursa Malaysia KLCI"), ("^STI", "Straits Times, Singapore"), ("^HSI", "Hang Seng, Hong Kong"), ("^N225", "Nikkei 225, Japan"),
        ("^FTSE", "FTSE 100, UK"), ("^GDAXI", "DAX, Germany"), ("^FCHI", "CAC 40, France"), ("^BSESN", "Sensex, India"), ("^AXJO", "ASX 200, Australia")],
}
POPULAR = [("SPY", "S&P 500, as a fund", "Funds"), ("AAPL", "Apple", "Shares"), ("NVDA", "NVIDIA", "Shares"), ("TSLA", "Tesla", "Shares"),
           ("1155.KL", "Maybank", "Shares"), ("GLD", "Gold, as a fund", "Funds"), ("USO", "Crude oil, as a fund", "Funds"),
           ("BTC-USD", "Bitcoin", "Crypto"), ("EURUSD=X", "Euro in US dollars", "Currencies"), ("^GSPC", "S&P 500", "Indexes")]
# Yahoo calls GC=F "Gold Feb 27", after the month it's on now.
PLAIN = {ticker: name for names in BROWSE.values() for ticker, name in names}
# Futures on money, shares and bonds, which aren't commodities.
FINANCIAL = {"YM=F", "MYM=F", "ZB=F", "ZN=F", "ZF=F", "ZT=F", "UB=F", "TN=F", "ZQ=F", "DX=F"}
FARMED = {"LE=F", "GF=F", "HE=F", "DC=F"}       # the only commodities on CME, beside its shares and currencies
US = (*EXCHANGES["NYSE"], *EXCHANGES["Nasdaq"])
PAGES, ALL = 8, 24  # the 2,000 biggest on an exchange, and everything on the largest
FUND = re.compile(r"\b(ETF|BeES)\b", re.IGNORECASE)
OFFLINE = "Couldn't reach Yahoo. Check the network."


def row(ticker: str, name: str, exchange: str, kind: str) -> dict:
    return {"ticker": ticker, "name": name, "exchange": exchange, "kind": kind}


def wanted(ticker: str, name: str, code: str, kind: str) -> bool:
    """Leaves out futures that aren't commodities, single months, and trading variants of the same thing."""
    if WORDS.get(kind) != "Commodities":
        return kind in WORDS
    return (ticker.endswith("=F") and ticker not in FINANCIAL and " TAS " not in name
            and (code in ("CMX", "NYM", "CBT", "NYB") or ticker in FARMED))


def lookup(words: str, kind: str) -> list[tuple[str, str, str, str]]:
    """Yahoo's matches: ticker, name, exchange code, type."""
    import yfinance
    got = getattr(yfinance.Lookup(words), f"get_{'stock' if kind == 'equity' else kind}")(count=100)
    if not len(got):
        return []
    names = got["shortName"] if "shortName" in got else got.index.to_series()
    return [(str(t), str(n) if isinstance(n, str) else str(t), str(e), str(k).lower())
            for t, n, e, k in zip(got.index, names, got["exchange"], got["quoteType"])]


@functools.lru_cache(maxsize=64)
def listing(codes: tuple[str, ...], kind: str, pages: int) -> list[tuple[str, str, str, str, float | None]]:
    """What trades on some exchanges, biggest first, 250 to a page: as lookup(), and years since it first traded."""
    import yfinance
    query, by = (yfinance.EquityQuery, "intradaymarketcap") if kind == "equity" else (yfinance.ETFQuery, "fundnetassets")

    def page(n: int) -> dict:
        return yfinance.screen(query("is-in", ["exchange", *codes]), offset=250 * n, size=250, sortField=by, sortAsc=False)
    first = page(0)
    more = range(1, min(pages, -(-first["total"] // 250)))
    with ThreadPoolExecutor(4) as pool:
        quotes = first["quotes"] + [q for got in pool.map(page, more) for q in got["quotes"]]
    now = time.time()
    return [(q["symbol"], q.get("longName") or q.get("shortName") or q["symbol"], q.get("exchange", ""), kind,
             (now - q["firstTradeDateMilliseconds"] / 1000) / 31_557_600 if q.get("firstTradeDateMilliseconds") else None) for q in quotes]


def on(codes: tuple[str, ...], kind: str, listing, pages: int) -> list:
    """An exchange's shares or funds. Yahoo files some exchanges' funds under shares."""
    found = listing(codes, kind, pages)
    if kind == "etf" and not found:
        found = [(t, n, e, kind, age) for t, n, e, _, age in listing(codes, "equity", ALL) if FUND.search(n)]
    return found


def find(words: str = "", exchange: str = ANY, kind: str = EVERYTHING, lookup=lookup, listing=listing) -> list[dict]:
    """What to list. Nothing typed means the biggest that are old enough to test."""
    words = " ".join(words.split())
    codes = tuple(EXCHANGES.get(exchange, ()))
    yahoos, listed = KINDS.get(kind, ("all", True))
    if not listed:
        codes = ()
    built_in = [row(t, n, "", k) for k, names in BROWSE.items() if kind in (k, EVERYTHING) for t, n in names]
    first = []
    if not words:
        if kind in BROWSE:
            return built_in
        if not codes and kind == EVERYTHING:
            return [row(t, n, "", k) for t, n, k in POPULAR]
        for pages in (1, ALL):      # Korea's funds aren't sorted, and its first page is all new ones
            found = [f[:4] for f in on(codes or US, "etf" if kind == "Funds" else "equity", listing, pages) if f[4] and f[4] >= YEARS]
            if found:
                break
    else:
        if re.fullmatch(r"[A-Za-z]+\.[ABab]", words):
            words = words.replace(".", "-")         # Yahoo writes BRK.B as BRK-B
        said = words.lower()
        found = [f for y in ((yahoos, "mutualfund") if kind == "Funds" else (yahoos,)) for f in lookup(words, y) if wanted(*f)]
        if codes:       # Yahoo's search stops at 100 for the whole world
            here = [f[:4] for y in ("equity", "etf") if yahoos in (y, "all") for f in on(codes, y, listing, PAGES)]
            found = [f for f in here if all(w in f"{f[0]} {f[1]}".lower() for w in said.split())] + found
        else:
            first = [r for r in built_in if said in f"{r['ticker']} {r['name']}".lower()]
    rows = first + [row(t, PLAIN.get(t) or " ".join(n.split()), NAMES.get(e, "") or ("" if not KINDS[WORDS[k]][1] else "Other"), WORDS[k])
                    for t, n, e, k in found if (not codes or e in codes) and not t.startswith("0P")]       # 0P: funds Yahoo has no name for
    if words:
        def order(r: dict) -> tuple:
            named = r in first and re.match(rf"{re.escape(said)}\b", r["name"].lower())      # "gold" is the metal, not the ticker GOLD
            return not named, r["ticker"].lower() != said, r["exchange"] == "Other"
        rows.sort(key=order)
    seen = set()
    return [r for r in rows if not (r["ticker"] in seen or seen.add(r["ticker"]))][:60]


def answer(question: dict, find=find) -> dict:
    reply = {"id": question.get("id"), "found": [], "trouble": None}
    try:
        reply["found"] = find(str(question.get("words", "")), question.get("exchange", ANY), question.get("kind", EVERYTHING))
    except Exception:
        reply["trouble"] = OFFLINE
    return reply


def quiet() -> None:
    import yfinance
    from argus.files import home
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    yfinance.set_tz_cache_location(str(home() / "cache"))
    yfinance.config.debug.hide_exceptions = False


def serve(lines, say, find=find, ready=quiet) -> None:
    """Answer the app until it goes away. Only the newest question matters, so older ones waiting are skipped."""
    say(json.dumps({"exchanges": [ANY, *EXCHANGES], "kinds": [EVERYTHING, *KINDS], "unlisted": [k for k, v in KINDS.items() if not v[1]]}))
    waiting = queue.SimpleQueue()

    def read():
        for line in lines:
            waiting.put(line)
        waiting.put(None)
    threading.Thread(target=read, daemon=True).start()
    ready()
    while (line := waiting.get()) is not None:
        while not waiting.empty():
            newer = waiting.get()
            if newer is None:
                return
            line = newer
        try:
            question = json.loads(line)
        except ValueError:
            continue
        say(json.dumps(answer(question, find)))
