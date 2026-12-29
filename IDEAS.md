# Ideas

Parked. Not promised.

Options, once planned as 5.8 and then 5.9: delta, theta and the rest, for US tickers only. Kyle: "nice to have". [Design](docs/superpowers/specs/2026-12-26-sliders-and-options-design.md), [research](docs/research/2026-12-26-options-and-strategies/README.md).

From building Argus 5:

- Futures prices joined up between contracts, so gold and oil can be tested without a fund.
- Interest on cash, so strategies that sit out aren't marked down for it.
- Your own costs, per ticker.

From the reviews of 5.8's comparison (role-played reviewers):

- A "now" row: how far below its year's high, last month's move, and the next results date. The engine already sends all three.
- In the strategy grid, each one's worst drop and number of trades beside its growth, and the trading cost as a figure.
- A sign that a strategy's row can be clicked, such as a small arrow, with 5.7's icons and kinds.
- A Full chart button on the comparison, and ticker names in the table that open their pages.
- In a narrow window, dashes as well as colours for the lines, or a tap to pick one out.
- The chart's in-between values for VoiceOver.
- Compare opens the last comparison again. Saving one as a watchlist covers most of this.
- The pairs' words closer to their names in a wide window.
- YTD, "split" and "future" explained where they're used.
- "In its own currency" under "A bad month" too.
- In the ranking, each ticker's worst fall held and with the typical strategy. Falling less is the reason to use a rule at all.
- Names in the ranking that open their pages, since "2 of 9" makes you ask which two.
- Going from four tickers to five and back brings back the panel and the chosen strategy.
- "Dividends included" said beside the growth wherever it's shown, or a dividends row.
- The open list's name on the comparison, not only "Saved".
- A list that also keeps its range.

From planning the sidebar:

- The number filter on the tickers you've tested, such as `drop<40`. More useful there than on six strategies.
- A watchlist, and a note when a strategy changes its mind. Two role-played traders wanted it.
- Prices within the day.
- How far the price moved on its last eight results days.
- A share's dividends year by year, and return on equity for banks.
- A currency's, future's or coin's own questions. They only have three today.
- Command-1 to Command-4 for the date ranges.
- Measures made for banks, which the debt and spare cash figures don't suit.

From the earlier versions (trading games, a portfolio picker and an advisor, on `brainstorm/next`):

- Other trading hubs, each with its own currency and local shares. Unlock more hubs during a run.
- Random age, savings and starting point for each run.
- Remixed history: real 12-month blocks in a new order, clearly labelled.
- What-if crises: Kyle writes the assumptions.
- Simple adjustments to a strategy, such as "get out after a 10% fall", compared with the original.
- A ten-ticker portfolio from 2010, and a locked portfolio followed from today.
- The advisor's end game: up to four tickers at once, a finder on each, and one last model to compare them.
- Four AI models each start with RM10,000 in the same simulated market, and you see who ends up richest. From Kyle's chats on 2026-12-21, where it was one episode idea for a video series.

From the design team, not built:

- A field notebook that fills in as strategies fail on you.
- A one-line note to your next self.
- A book of falls: which of the 15 big falls you've lived through, and how each split coped.
- Guess whether the years were kind or hard before the reveal.
- A range for your worst fall that you're 80% sure of, checked over ten runs.
- An "I think I know this one" button, for when you recognise the years.
- Making "when I'm down 10%" a real rule, with a way back in.

From 5.8's build:

- 5.7's "Your version" sliders have grey knobs in a narrow window, because the panel's shadow covers them. `Detail.swift`'s `over` needs what `ComparePage.swift`'s got.

From stage 4's reviewers:

- One line in sight: "Before tax and money-changing fees."
- "Same split, just holding", or the last answer, in small type beside the new one.
- What the chosen strategy does, without leaving the mix.
- Leave out "Try again" where trying again can't help.
- "· mix" on a watchlist's tile that has one.
- "Old figure" said by VoiceOver while a new answer is on its way.
- Take the first day's trading cost out of a mix that starts on a ticker's first tested day.
- Say "earlier falls aren't counted" on the chart's own line, or "from Jun 2022" beside the mix's two main figures, for when the full reason is below the fold.
- Keep the table's columns when the mix opens in a small window.

## Left from 5.9

Small things the reviewers found and nobody has fixed. None loses data or gives a wrong figure.

Watch for these on the first real runs:

- Yahoo may refuse company figures in a way Argus doesn't take as "slow down".
- An error on Yahoo's side can look like "no figures", and then waits a week.
- If Yahoo's volumes change every day, the file grows faster than planned.

Worth doing at some point:

- One damaged price stops all collecting until a backup is put back. It could stop only that ticker.
- If every run is cut off during a download, a ticker that was cut off can wait a long time for its turn.
- Backups check every ticker's newest prices, not the older versions behind them.
- `describe_data` can't be asked about a past date, as `read_data` can.
- If the fullest backup is damaged too, Argus goes on naming it. It could name the next one.
- Files made for agents in `exports/` are never cleared.
- `argus data` still says the daily run is on if the project folder has been moved.
- The note that Yahoo changed old prices can be missed if a comparison saw the change first.
- `store.py` is over 1,000 lines. The job list and backups could be files of their own, and the numbering could be shorter.
