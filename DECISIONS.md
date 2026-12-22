# Decisions

Calls made while building Argus 5, and why. Kyle's own decisions are in [STATUS.md](docs/STATUS.md).

| Call | Why |
|---|---|
| Rewrote it in this repo, not a new one | A new repo loses the history for no gain. The engine parts that had passed outside checks were carried over, and the rest is gone from this branch |
| Kept February's forest, though the design in chat dropped it | Kyle's go-ahead was "fix the Feb version". It's one file, so it's easy to delete |
| Dropped February's four "on-chain" signals | They were made from price and volume, not from any blockchain |
| Holding is what strategies are compared with, not a strategy itself | It's the one to beat. Listing it as a result would count it twice |
| "Beats holding" needs both a better return for risk and better than 95% of random timings | Either alone is easy to get by chance |
| A strategy that lost money, or never traded, is always "no better" | On a ticker that fell 100%, losing 98% scored as better. True, and useless |
| Return for risk ranks strategies, not money made | A strategy that sits in cash half the time makes less money almost by definition, so the money is shown beside it |
| Every setting is chosen again each quarter from the past two years | Tuning on all of history was February's main fault |
| At least 5 years of daily prices, with a warning under 10 | Two years go on the first lesson, so 5 leaves three to be tested on |
| A day counts once the date at the exchange has moved on | Yahoo shows half-finished days. This is late by a few hours, and never wrong |
| One rule for bad prices: start after the last unusable day, and say so | February's rules guessed at repairs |
| Days with a missing price are left out, not repaired | Yahoo leaves the newest close blank for a day on Asian exchanges, which would otherwise refuse the whole ticker |
| Days nobody traded where the price jumps over 1.5 times are left out | Yahoo doubles M&M.NS on 12 holidays. Zero volume shows it that same day, so this uses no hindsight |
| A price that doubles or halves is mentioned, not removed | It may be real. A lower limit called real crashes mistakes (NVDA in 2004, Bitcoin in 2020) |
| 365 days a year only when both Saturdays and Sundays are usual | India's exchange opens on the odd weekend, and still has a 252-day year |
| Costs are fixed guesses by type of ticker | Real costs depend on the broker. Low guesses flatter strategies that trade a lot |
| The last day's decision is shown but never traded in the test | There's no later price to score it with |
| Forest trees are built one at a time | More threads gave no gain. It's most of the wait: about 20 seconds on 30 years of prices |
| First quarters have less warm-up than later ones | The alternative is throwing away the first year of tests |
| A shorter download is ignored for 15 days, then used | Usually it's a hiccup at Yahoo. After that, old prices are worse than less history |
| Opens that only repeat the last close are mentioned, not repaired | It affects old indexes and quiet shares, and there's no better price to use |
| The luck score wasn't adjusted for short histories | It's slightly generous there, and those already carry a warning |
| No guard against two runs of the same ticker at once | The app runs one at a time. Files are swapped in whole, so the last one wins |
| Built by three agents on separate files, then checked by two that hadn't seen the work | Kyle asked for several agents |
