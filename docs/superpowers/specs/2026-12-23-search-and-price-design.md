# Argus 5.1: search first, price in the middle

Kyle, 2026-12-23, after seeing 5.0: "not exactly what Im looking for, I want Argus to open up with a search bar, drop down on the left for the type such as NYSE etc. then filters on the right for commodities etc, Once selected it will display the five charts at the bottom and overall performance at the top". Then: "add a chart for the stock price from inception to now. only display one strategy at a time if selected, all if none is selected and none whatsoever if a button is clicked." Then: "run some subagents to check and see performance and user experience, among other factors… build it and merge".

It replaces the window in the [first design](2026-12-23-walk-forward-design.md). How strategies are tested stays the same.

## Search page (what it opens on)
- One row: exchange menu on the left, search box, type menu on the right.
- **Exchange:** All exchanges, NYSE, Nasdaq, Bursa Malaysia and other large ones.
- **Type:** Everything, Shares, Funds, Commodities, Crypto, Currencies, Indexes.
- Commodities, crypto, currencies and indexes don't belong to a stock exchange: picking one sets the exchange to All, and picking an exchange while on one sets the type to Shares.
- With nothing typed: tickers already tested, then the biggest names for that exchange and type.
- Results follow the typing. Return opens the first. Clicking one opens its saved result, or tests it.
- No network: say so in one sentence, and still list what's been tested.

## Result page
Top to bottom:
1. **Back to search**, ticker and name, "Test again" when it wasn't tested today, and any warnings.
2. **Overall:** just holding, the best strategy (or the selected one), and the verdict.
3. **Price** from the first day to now, on a log scale, dividends included, with strategies drawn over it. Each starts at the price on the day its test begins, two years in.
4. **Five small charts,** one per strategy against just holding, all on one scale.

| State | Big chart | Small charts |
| --- | --- | --- |
| Nothing selected | Price and all five | Shown |
| One selected | Price and that one, and what it's doing now | Shown, that one marked |
| Hide strategies clicked | Price only | Gone |

Pointing at the big chart shows the date and the values there.

## Engine
- `argus serve` stays open for the app: one JSON question per line in, one JSON answer out. It stops when the app does. `argus search` is the same for people.
- Search, listing by size and type filters come from Yahoo. Commodities, crypto, currencies and indexes have a short built-in list to browse.
- Futures are only offered as commodities, in their continuous form (`GC=F`), without single months.
- `result.json` becomes format 2, adding `"price": {"dates": [...], "close": [...], "start": 12.3}`. `start` is the opening price where the strategies' test begins.
- The forest goes, and scikit-learn with it: five strategies, as Kyle asked for five charts. It beat holding on 2 of 8 tickers and was most of the wait.

## Done means
1. It opens on search, with the menus where Kyle asked.
2. Search finds shares on several exchanges, funds, commodities, crypto, currencies and indexes by name.
3. All three chart states work.
4. The strategies' numbers are the same as in 5.0.
5. Searching feels instant and a test takes seconds. Both are measured.
6. Subagents have checked speed, ease of use and correctness, and real faults are fixed.
