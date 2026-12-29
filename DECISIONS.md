# Decisions

Calls made while building Argus 5, and why. Kyle's own decisions are in [STATUS.md](docs/STATUS.md).

| Call | Why |
|---|---|
| Rewrote it in this repo, not a new one | A new repo loses the history for no gain. The engine parts that had passed outside checks were carried over, and the rest is gone from this branch |
| Dropped February's forest in 5.1, after keeping it in 5.0 | Kyle asked for five charts. It beat holding on 2 of 8 tickers, was most of the wait, and needed a large library to itself |
| Dropped February's four "on-chain" signals | They were made from price and volume, not from any blockchain |
| Holding is what strategies are compared with, not a strategy itself | It's the one to beat. Listing it as a result would count it twice |
| "Beats holding" needs both a better return for risk and better than 95% of random timings | Either alone is easy to get by chance |
| A strategy that lost money, or never traded, is always "no better" | On a ticker that fell 100%, losing 98% scored as better. True, and useless |
| Return for risk ranked strategies, not money made, until 5.6 | A strategy that sits in cash half the time makes less money almost by definition, so the money is shown beside it |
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
| First quarters have less warm-up than later ones | The alternative is throwing away the first year of tests |
| A shorter download is ignored for 15 days, then used | Usually it's a hiccup at Yahoo. After that, old prices are worse than less history |
| Opens that only repeat the last close are mentioned, not repaired | It affects old indexes and quiet shares, and there's no better price to use |
| The luck score wasn't adjusted for short histories | It's slightly generous there, and those already carry a warning |
| No guard against two runs of the same ticker at once | The app runs one at a time. Files are swapped in whole, so the last one wins |
| Built by three agents on separate files, then checked by two that hadn't seen the work | Kyle asked for several agents |

## 5.7: sliders, four more strategies, and colour

| Call | Why |
|---|---|
| "Unlikely to be luck" now means beating 99% of random timings, not 95% | Nine strategies a ticker would otherwise throw up a lucky one every other ticker |
| Only the best two and worst two are in colour. The rest are grey until pointed at | Nine colours at once can't be told apart |
| Every strategy keeps one colour on every ticker | It used to depend on its place in the file list |
| The last two line colours are yellow and indigo | The first choice made three greens. These were picked by measured distance, colour-blind eyes included |
| Names at line ends only on charts 600 or wider | Below that they'd take a quarter of the chart. The list has the names |
| Amber means careful. No pill about a stock is green or red | Green and red read as buy and sell |
| Your settings are never ranked, and the count of tries is shown | Picking a setting by looking back is how backtests lie |
| A setting counts as tried after 0.4 s | Sliding past isn't trying |
| Sliders go back when the holding time, the ticker or the prices change | Their starting places depend on it |
| "Buy a bit every month" is a card, not a tenth strategy | It adds money, so its return can't be compared. It's hidden for indexes, currencies and futures |
| It comes before the ranking for "Over 5 years", and after it otherwise | It suits someone in for years |
| The strategy search can't filter by kind or by the last five years | It would add new things to type, for little |

## 5.6: one page with a strategies panel

Kyle tried the first layout, below, and chose one page, a panel on the right, four cards, a search and a list, all by this year's profit. These are the calls made inside that.

| Call | Why |
|---|---|
| Just holding is counted the strategies' way, from open to open | They trade at the next open. Against the chart's closing prices, the comparison would be unfair by up to a few points. The **?** says so |
| "Just holding made ... None did better" stands above the cards | Green is the best of five, and can still be worse than doing nothing. On Apple and SPY this year, all five are |
| The panel turns the chart to this year, and closing it turns it back | The lines, the cards and the list should cover the same time |
| The strategies are only on the chart while the panel is open, and only those the search finds | It replaces the Hide button and the names under the chart |
| A chosen strategy's cards still cover its whole test | One year is too short to judge a rule |
| A page that keeps its columns glides over. One that goes from two to one is there at once | Its cards flew across each other |
| Choosing a strategy pushes the list aside, its cards arrive in turn, and its line draws itself across the chart | Kyle: it "feels flat". With Reduce Motion on, it's a short fade |
| Which strategies were less bumpy is no longer counted at the top | The list is about profit now. Each strategy's own cards still say it |

## 5.6, first layout: the Strategies page matches

The explanations, keywords and sources are kept. The tabs, the sliding list and the names under the chart are gone.

| Call | Why |
|---|---|
| The chart is the same block on both tabs, no longer taller on Strategies | Kyle asked for the same chart. This replaces 5.5's 0.42 |
| The list slides over the page and closes once you choose | It would otherwise cover the cards it just filled |
| Strategy names sit under the chart as buttons | They're the key to the colours, and a way to choose without opening the list |
| Escape closes the list first, then the chart, the strategy and the page | Whatever is on top goes first |
| Cards run does, here, when, luck, from | In the first order the right column ended far above the left |
| A keyword opens its meaning on the page, and the link sits inside that | A click on a word shouldn't throw you out of the app |
| Two notes are shorter than the design's wording: "Neither tested Argus's exact rule." and "Last step", with its date | They kept the cards under 60 words |
| SSRN, NBER and investor.gov aren't linked | They refused automated reading, so what they say couldn't be checked |
| Each strategy's setting says "Re-chosen each quarter" | The result covers every setting it used, not only the last. On Apple, Breakout spent 59 of 177 quarters on the one shown |
| The luck line starts "For the bumps taken" | Beside "It made less", "better than 99% of random dates" read as a contradiction |
| The way to the list keeps its name when the other buttons shrink to symbols | It's now the only way to the ranking |
| The holding-time row on the stock page wraps in a very narrow window | Not asked for, but the page was pushed off the edge there, and it was four lines |
| A strategy Kyle writes shows no "When" or "Where from" card | Argus doesn't know either, and won't guess |
| The sliders, cards, filter and tags become 5.7 | This came first |

## 5.5: a roomier ticker page

| Call | Why |
|---|---|
| The ticker, price and tabs stay put while the page scrolls | You always know what you're reading about, and the other tab is one click away |
| On Strategies the chart is taller, 0.42 of the window's height | It's half as wide there, so it's still under a third of the window |
| The chart never grows past 360 points, and the page past 1240 | On a big screen the space goes to the answers, and lines stay readable |
| Cards fill left, right, left, right, and each column packs upwards | It keeps the order that suits the holding time, and opening one card leaves no hole beside it |
| Escape shrinks the chart, then closes the strategy, then goes back | One step at a time, the latest first |
| Changing tab closes the full chart | You change tab to read it |
| One column when the window is under about 824 wide | macOS can squeeze the window below its smallest size, and two columns don't fit there |
| The price label goes in the corner that hides least, and below the chart when it can't fit beside the pointer | A shorter chart left it nowhere to stand without covering the lines |
| The date of the figures moved up beside the tabs, and joins the warnings once it's a week old | It applies to both tabs, and can't scroll out of sight |
| This is 5.5, and the sliders, cards, filter and tags become 5.6 | They were designed around the sidebar this removes |

## 5.1: search, and the price in the middle

| Call | Why |
|---|---|
| The type menu starts at "Everything", the exchange menu at "All exchanges" | Kyle named the menus, not where they start. This way a search can't miss by accident |
| Picking commodities, crypto, currencies or indexes sets the exchange back to All | They aren't on a stock exchange, so the pair would always be empty |
| Clicking a small chart again shows all five | That's "all if none is selected". There's a "Show all" button too |
| Hiding also takes the small charts away, and the best strategy from the top | "None whatsoever" |
| Prices are drawn on a log scale, with dividends included | On an ordinary scale, NVDA is a flat line until 2020. Dividends are what the strategies are scored on, but they make old prices look lower than they were |
| Strategy lines start at the price on their first day | Then "above the price" means "made more than holding" |
| Commodities, crypto, currencies and indexes are browsed from a short list written by hand | Yahoo can only list shares and funds by size |
| Funds come before futures under commodities | Futures jump between contracts, so their results are shakier |
| Search is one engine process that stays open | Starting Python for every search would add most of a second |
| Results saved by 5.0 are tested again when opened | They don't hold the full price history. The saved prices are reused |

## 5.2: a dry opening

| Call | Why |
|---|---|
| It looks like a chatbot but doesn't act like one | There's no AI behind it, so the box says "Name a ticker" |
| No jokes on results, warnings or errors | Beside a verdict, a joke could pass for advice |
| Jokes are templates with slots, and code writes out every combination | Kyle asked for permutations. This way each one can still be read and checked |
| Jokes already told are remembered between launches | Otherwise a few would keep coming back |
| "Last tested" goes by when the result file was saved | The engine's list is alphabetical, and this needs no change to it |
| The count of lucky results is under "See all" | It's a caution about many tests, so it sits with the list of them |

## 5.3: the stock, in plain questions

| Call | Why |
|---|---|
| Built, checked and installed without a plan review | Kyle: "Loop and install, run some agents at the end" |
| Five figures added after the agents looked: newest results, cash left, number of shares, a bad month, and a fund's biggest holdings | He asked for everything a researcher or trader may need. Results-day moves and dividend history are in [IDEAS.md](IDEAS.md) |
| No score and no "buy" | Same as the design. Two lines that read as advice were reworded |
| Strategy lines show only on the Strategies tab | Nothing names them on the other tab until 5.4's tags |
| "Less bumpy for what it made" replaces "better" | "Better" was read as "made more". The money is now said first |
| Averages, highs and lows use real closes. Moves, falls and returns count dividends | The first are looked up elsewhere. The second are what you'd have earned |
| A suspicious price is mentioned beside the fall, not removed | Removing it could hide a real crash |
| Changes in the number of shares of over four times are left out | More likely a split Yahoo missed |
| The tab is called Overview for anything that isn't a share | "The stock" is wrong for gold |
| Trades a year and the last five years of each strategy wait for 5.4 | They belong with its cards |
| Results from 5.2 are tested again when opened | They lack the new figures. The saved prices are reused |

## 5.4: symbols, pictures and polish

| Call | Why |
|---|---|
| No separate mockup | Kyle: "Loop for symbols and pictures" |
| This is 5.4, and the cards, filter, sliders and tags become 5.5 | Both rebuild the same sidebar |
| "Less word heavy" means at most half of 5.3's words on a freshly opened ticker | It needed a number. The longer holding times only have to show clearly fewer, because years of figures need labels |
| Sentences moved behind a **?**, and cautions stayed out | Hiding a caution would mislead |
| No red or green on results | They read as sell and buy. An agent's idea for green and red change labels was turned down for this |
| No ticks or medals on strategies | They read as advice |
| Losses are hollow | A colour would have broken the rule above |
| Pictures share a scale that starts at zero, or never zooms in on a small gap | Stretching each one made small moves look large |
| Below a certain width, the buttons over the chart keep only their symbols | Otherwise they push the sidebar off the edge |
| Strategies keep their colours, including a green and a red | The beginner agent found them misleading. They're only names for lines, and changing them is Kyle's call |

## 5.8: comparing tickers

Calls made while building from the [handover](docs/superpowers/specs/2026-12-26-compare-handover.md). The exact rules are in the [plan](docs/superpowers/plans/2026-12-26-compare.md), under "What the plan settles".

| Call | Why |
|---|---|
| A range starts on the first day every ticker has a price no more than 7 days old, and says what shortened it | Markets close on different days, and a comparison from different starts isn't one |
| If a ticker's days are exactly its page's, its page's saved figures are used | They match to the last digit |
| Strategies are compared over the days all their saved balances cover, and say so | They start two years after the prices do |
| "Do they move together?" always uses up to five years, by the week | A year to date is too short to say, and markets close at different hours |
| A rate that leaps over 10% in the last 5 days waits, and the day before's is shown with its date | Yahoo's mistakes look the same as a real leap until the next days come in |
| A rate that's 5 to 10% out for one day, then wholly back the next, is dropped too | The handover's rule starts at 10%. The sums check found Yahoo's euro on 8 October 2008 and yuan on 18 July 2011 just under it |
| If any rate is missing, everything goes back to own currencies | Half converted would be worse than not at all |
| Each ticker keeps its colour while others come and go | A colour that moves to another line misleads |
| "Worst drop" is bold only if the same ticker is mildest in both currencies | The bold would argue with the line under it |
| "Did better than just holding", never "beat" | It's often a smaller loss |
| The strategies go over the page when standing beside it would break the table | The columns are the point of the page |
| Escape closes the panel, then stops a test, then leaves | One thing at a time, the nearest first |
| The main session built the five-to-eight views itself | Both halves were small and sat inside stage 1's files |
| The ranking goes by neither the currency nor the range, and hides both controls | It's in each ticker's own currency, over every day all their strategies share |
| "Typical" is the middle strategy, and one that lost everything counts as losing it all | An average would let one lucky strategy carry a ticker |
| "Stood out" in the ranking follows the same rule as the ticker's own page | Two counts under one name would disagree |
| The ranking opens by saying how often holding did better, and that first isn't "best to own" | Two reviewers read the top row as the pick. The order is often holding's growth upside down |
| Lines five and six are yellow and lavender, and the last two colours only ever mark names | They stay furthest apart for each common kind of colour blindness |
| Only the engine writes `watchlists.json`, one change at a time | One writer can't lose another's change |
| Opening a list uses its currency, without changing the one you last picked | A list for Singapore shouldn't move everything else |
| The range isn't kept in a list | The handover lists the tickers, the currency and the mix |
| Testing old tickers again keeps their old figures if it fails | Old figures with a date beat none |
| A mix resets on the first day of the year when every market in it is open | Nobody can trade in a closed one |
| A mix has to be in one currency, so without rates it's refused | Adding up growth in different money isn't a mix anyone could hold |
| Each ticker beside a mix is just held, even when the mix uses a strategy | That's the plain choice it has to beat |
| A mix always stands beside the page, even if the table gives up its columns | You judge it by its line on the chart |
| Growth and worst drop stay above the sliders | They're what a drag is for |
| A split is remembered for each set of tickers until you leave the comparison | Taking one out by mistake shouldn't cost the rest |
| The small program that clicks through the window isn't in the repo | It's a test tool with one user, and would need upkeep |

For Kyle, from the reviewers: they'd like the comparison to start with where each ticker stands now. It's in [IDEAS.md](IDEAS.md), not built. The handover says the five-or-six view has "no explanations"; each row kept its **?**, because the beginner used them.

Also for Kyle: a mix that's just held is built from the tested results, as the handover asks, so a young ticker makes it start two years late and its figures differ a little from the table's. The trader would build it from prices instead. It would match the table, but then not the strategies beside it.

## 5.9: one place for the data, and a way in for agents

Calls made while building from the [plan](docs/superpowers/plans/2026-12-26-data-store.md) with Kyle away. The plan has the earlier ones, under "Settled here".

**What's kept**

| Call | Why |
|---|---|
| Whole price histories and bare exchange-rate closes are stored as two kinds of download | Mixed together, a short answer for a rate could leave a hole in the history that strategies are tested on |
| A download older than the newest one held is refused, and Argus says so | A wrong clock would otherwise make old prices look like the latest |
| Volumes, dividends and splits have to match exactly. Prices may differ by 1 part in 10 million | It should keep what Yahoo said. If volumes change a lot from day to day, the file grows faster, which the first week on the Mac will show |
| A company reply that's cut short is shown if there's nothing else, but never saved | Half an answer shouldn't pass for the truth |
| Every download has a checksum, checked each time it's read | One changed byte gave wrong prices without a word in about a quarter of reads. Now Argus says the file is damaged |
| A download's number is never used twice, even after a restore | Results name their prices by it. After a loss, numbers carry on from the clock, so they turn large |
| A result whose prices are gone says "Test it again" | The nearest prices would look right and be wrong |

**Moving, backing up and restoring**

| Call | Why |
|---|---|
| If a ticker's old files can't be read, the rest still move. A full disk stops the whole move | One will never work, and the other will once there's room |
| `argus remove` keeps old files that never made it in | They may be the only copy |
| Backups check every price, which takes several seconds on a full file | A damaged file must never push out the good backups |
| The backup with the most downloads is never cleared, whatever its date | A clock set ahead once made the best backup look like the oldest |
| Restoring an older backup renames the newer ones instead of deleting them | Changing your mind should be possible |
| There's a small lock file beside the data | Without it, a save during a restore could be lost |

**Collecting**

| Call | Why |
|---|---|
| No ticker is dropped for good. One that Yahoo doesn't know is asked for again each week, or each day if it's on Argus's own list | Yahoo is sometimes wrong about what exists |
| Tickers asked for by name take turns with the daily list | Agents can't push the daily list aside by asking for more |
| A ticker that crashes the collector goes to the back | It could otherwise stop everything behind it |
| The daily run stops collecting after 3 hours, or 4 for tickers asked for by name | The day's backup should still be made |

**Agents**

| Call | Why |
|---|---|
| Currency pairs with CAD, SGD, ADA or XLM on either side are hidden too | They're the hidden tickers' prices under another name |
| Price to earnings and yield use the prices held when the company reply came | The same version has to give the same answer every time |
| Yahoo's own words stay in a field of their own | An agent could take them for instructions |
| Any agent can cancel what another asked for, but not the daily list | Requests for one ticker are shared, and the tool says so |

For Kyle: this branch has no Claude credit lines and is under his name, as he asked.
