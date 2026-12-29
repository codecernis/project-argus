# Status

Status: done

Summary: A Mac app that tests trading strategies on real market prices.

Read this first.

## Now

**Argus 5.9 is on `main` on this Mac and in `~/Applications`**, installed from `~/developer/project/argus`. It's on GitHub too. All downloads now go into one file that's only added to, with backups, an optional daily run, and a way in for AI agents (`argus agent`). The app looks the same. It gave the same answers as 5.8 on copies of the real data, collected five tickers from the real Yahoo, and was clicked through. Collecting all 200 and the daily run haven't been tried. [Plan](superpowers/plans/2026-12-26-data-store.md).

**To go back to 5.8:** quit Argus, check out `977a976` in `~/developer/project/argus`, and run `scripts/build-app --install`. The old data files are still in place, with a copy in `~/Library/Application Support/Argus backup 2026-12-29 (5.8)`. The app in that backup isn't enough by itself, because it uses whatever engine is in the main folder.

**From 5.8:** press **Compare** on a ticker to put two to eight side by side in two currencies, save them as a watchlist, or split money between up to four and see what that mix would have done. [Handover](superpowers/specs/2026-12-26-compare-handover.md), [plan](superpowers/plans/2026-12-26-compare.md), [reviews](reviews/2026-12-compare/README.md).

**From 5.7:** a ticker is one page of plain questions, and a **Strategies** pill opens a panel that ranks nine strategies this year. Each has sliders with a live dashed line. There are line names on the chart, coloured pills, and a "Buy a bit every month" card. A win has to beat 99% of random timings. Results from 5.6 are tested again when opened, on the saved prices. [Design](superpowers/specs/2026-12-26-sliders-and-options-design.md).

Evidence and limits are in [PROOF.md](../PROOF.md), calls made in [DECISIONS.md](../DECISIONS.md), faults found in [CHECKS.md](../CHECKS.md).

## Next

1. **Finish trying 5.9 on this Mac,** with Kyle's go-ahead for each step: Task 9 of the [plan](superpowers/plans/2026-12-26-data-store.md), from step 5.
2. **Then let agents test and breed strategies.** The [development strategy](superpowers/specs/2026-12-26-hunter-design.md) comes after a week of good daily runs. Nothing of it is built. Options is parked in [IDEAS.md](../IDEAS.md).

## Open

**In good shape, nothing being built** (Kyle, 2026-12-30). Kyle intends to move its screens onto one Rust stack with Hestia later; the Python engine would stay. See `~/developer/project/hestia/docs/DESIGN.md`.

1. **Kyle:** the unticked checks in [PROOF.md](../PROOF.md).
2. Left alone, for Kyle to keep or delete: the old version's `prices/`, `results/` and `engine.log` in `~/Library/Application Support/Argus`, the throwaway pages in `spike/` in `~/developer/project/argus-brainstorm`, and the branches `feat/redesign`, `feat/sidebar`, `feat/dry-opening`, `rewrite/walk-forward` and `brainstorm/next`. They and `feat/roomier`, `feat/strategies-page`, `feat/sliders-options` and `feat/compare` are from before the history was rewritten to remove credit lines. `main` has all their work, so don't merge or push them.

## Timeline

Files from the brainstorms are on `brainstorm/next`, not here.

| When | What |
| --- | --- |
| 2026-02-26 | v3.3, the Bitcoin backtester |
| 2026-12-21 | Yahoo data trial, throwaway prototype, and this design |
| 2026-12-21 | Design approved. Engine planned and built on `feat/engine` |
| 2026-12-21 | Strategies, luck check and app built, on Kyle's word to run through without stopping |
| 2026-12-22 | Three agents checked the outcome: the numbers matched an independent rebuild, and 17 faults were found and fixed over two rounds ([CHECKS.md](../CHECKS.md)) |
| 2026-12-22 | On Kyle's word: `feat/app` merged into `main` |
| 2026-12-22 | Replayed on top of the renamed history on GitHub (another session renamed the old commits on 2026-12-21). Same files, new commit ids; the working branches are gone because `main` holds all of it |
| 2026-12-22 | On Kyle's word: `main` and the tag `v3.3-bitcoin` pushed |
| 2026-12-22 | Permanent clone at `~/developer/project/argus`; installed to `~/Applications` and a full first run tested from there |
| 2026-12-22 | Brainstorm for the next version, with four research agents. Kyle said yes to a throwaway page |
| 2026-12-22 | Throwaway page built in `spike/`. Kyle played two runs: "actually quite entertaining" |
| 2026-12-22 | On his feedback: runs play out past the loss limit, strategies are labelled safe, medium or high risk from measured falls, and choosing is in 5% steps. Kyle then asked for a design team |
| 2026-12-22 | Three Sonnet designers, an Opus 5.6 advisor and two Sonnet builders: runs now have a need and a date, lanes show what each strategy is doing, pauses are clearer, and the review covers the need (spec). Kyle played one: the review punished a sensible switch to safety, and blamed strategies for falls before they were held (since fixed; the first isn't). Added the best and worst case to the review, with the news behind them |
| 2026-12-22 | Second design round, five agents: findings. One habit beats the game, and the review should judge by the need first. Then Kyle pointed out the drift from Epic Seven, so the workshop came first: a saved portfolio, three slots and a stat sheet. The five changes are still open. Waiting on Kyle to try it |
| 2026-12-23 | Kyle found the workshop too wordy and missing turns, and asked for portfolios as characters with six slots. Four agents designed it, and a second throwaway page, `spike/team.html`, was built: three characters, ten turns, three swaps (findings). Kyle: "its lost its original vision". Longer price history needs downloads Kyle hasn't approved |
| 2026-12-23 | Kyle agreed the vision: a handpicked portfolio with strategies slotted in, a turn being one crisis. Written up in the handover for a fresh session |
| 2026-12-23 | Kyle set two objectives: teach building a strategy, and make learning to invest fun. Drafted a one-slot test page, reviewed by three Sonnet subagents: the numbers matched a separate rebuild, and eight design faults were fixed in the draft. Nothing built |
| 2026-12-23 | Game design, education and Opus critic reviews of the one-slot draft. The critic: it drifted, having dropped the picks and the portfolio. On hold until Kyle picks A or B |
| 2026-12-23 | Kyle dropped the crisis game, both A and B: the tries "confirmed what I don't want". New direction: a portfolio picker |
| 2026-12-23 | Kyle refined it: an advisor that gives an opinion on a ticker, what others say, and a plan if they buy anyway |
| 2026-12-23 | Kyle: Qwen on the Mac collects the facts into files, and Sonnet or Opus writes the recommendation |
| 2026-12-23 | Kyle picked the Argus app, with a facts file per ticker between Qwen and a cloud model. Next is a small news test, waiting on a yes |
| 2026-12-23 | Kyle set the storage modes: one-off deletes, keep saves a small dated file, compare loads the full picture |
| 2026-12-23 | Kyle set the full loop: a frontier model suggests a strategy and up to four tickers, a Qwen finder checks each, and the facts come back for a verdict |
| 2026-12-23 | News test run: Qwen caught only 5 of 10 contradicted claims, so it failed, and Yahoo's news proved thin. Waiting on Kyle: Sonnet as the checker? |
| 2026-12-23 | Kyle: use Sonnet. It got 60 of 60 on the news test. Advisor design drafted, waiting on Kyle's approval |
| 2026-12-23 | Kyle asked if it's just a wrapper. Three agents: mostly yes, and the buy range shows no edge. Design on hold; recommendation waiting on Kyle |
| 2026-12-23 | Kyle floated scrapping this and building Argus elsewhere, after a review. Review: sound engine, purpose never settled. Nothing scrapped; waiting on Kyle |
| 2026-12-23 | Kyle chose a simple walk-forward engine for any ticker, as a rewrite of the whole repo, built by several agents. Three agents built it; two more checked it. The numbers matched a separate rebuild, and about 20 faults were found and fixed. Finished, waiting on Kyle to try it and say whether to merge |
| 2026-12-23 | On hearing what 5.0 looked like, Kyle said "not exactly what Im looking for": open on search with menus either side, the overall result on top, the price since inception, five charts below, and one strategy, all or none shown |
| 2026-12-23 | On Kyle's word, 5.1 built, checked by three agents (speed, ease of use, bugs), fixed, merged into `main` and installed. The forest was dropped. Not pushed |
| 2026-12-25 | Kyle, after using 5.1: make it look like a chatbot, with snarky lines and a large search bar. He agreed a working mockup and set the purpose: Argus should be fun to open, with dry jokes about finance in many permutations |
| 2026-12-25 | 5.2 built on `feat/dry-opening`: 91 greetings and 45 waiting lines. The result page and engine are unchanged. Waiting on Kyle to try it |
| 2026-12-25 | Kyle tried 5.2. On his word: merged into `main` and installed. Not pushed |
| 2026-12-25 | On Kyle's word: `main` pushed, with everything from 5.0 to 5.2 |
| 2026-12-25 | Traders Kyle knows liked Argus and asked for a sidebar with every strategy, sliders, and the best and worst on top. Kyle added: the metrics to judge if a stock is worth buying, plain explanations, profiles by holding time, and date ranges |
| 2026-12-25 | Researched with subagents: three role-played traders, explanations and strategy lists elsewhere, and investor profiles. Tuning a slider on the past mostly didn't last: 28 of 35 beat holding, and 9 of those 28 still did in the next five years |
| 2026-12-25 | Clickable mockup, changed on Kyle's word: a filter that takes `>20`, a plain list with the explanation at the top of the sidebar, and clickable lines with tags. He then asked for the design to be written, with no building yet |
| 2026-12-25 | Traders Kyle knows liked Argus and asked for a sidebar. Researched with agents, mocked up, changed on his word, and the design approved |
| 2026-12-25 | On his word ("Loop and install, run some agents at the end"), 5.3 built on `feat/sidebar`, checked by six agents over two rounds, fixed and installed. Not merged or pushed |
| 2026-12-25 | On Kyle's word: 5.3 merged into `main` and installed from there. Not pushed |
| 2026-12-25 | On Kyle's word: `main` pushed, with 5.3 |
| 2026-12-25 | Kyle asked for a redesign with Asteria as the reference, more symbols and pictures, and fewer words. On his word ("Loop for symbols and pictures, run agents"), 5.4 built on `feat/redesign`, checked by two agents and by driving the window, and fixed. Not installed, merged or pushed |
| 2026-12-25 | On Kyle's word: 5.4 merged into `main` and installed from there. Not pushed |
| 2026-12-25 | Soybeans, priced in US cents, read "USX" and were cut short on their tile. Fixed on Kyle's word, merged and installed. Not pushed |
| 2026-12-25 | On Kyle's word: `main` pushed, with 5.4 |
| 2026-12-25 | Kyle asked for less tightness and a smaller chart, based on how other apps do it. Three live ticker pages compared, and he chose one scrolling page over keeping the sidebar. 5.5 built on `feat/roomier`. Not merged, installed or pushed |
| 2026-12-26 | Kyle tried 5.5 and loves it. The price label no longer covers the lines. Merged into `main`, pushed and installed, as he asked |
| 2026-12-26 | Opening the installed 5.5 showed it breaks in a narrow window. Fixed, then merged, pushed and installed, as he asked |
| 2026-12-26 | Kyle asked for the Strategies page to match the stock page, with the list hidden behind a button and explanations with links to sources. He agreed the design ("So one cohesive page? I like it"). Sources found and read, plan written on `feat/strategies-page`. Nothing built |
| 2026-12-26 | On Kyle's word ("Build it here with your team of agents"), 5.6 built by two Sonnet agents and the main session, reviewed by an Opus agent, and driven in the window. Ten review faults and a narrow-window one fixed. Not merged, pushed or installed |
| 2026-12-26 | Kyle tried the tabs and sliding list and chose one page instead: a pill at the top right, a panel on the right, four cards, a search and a list. "Return" is this year's profit. Built the same day on the same branch |
| 2026-12-26 | Kyle: "Looking good", but choosing a strategy "feels flat". Motion added, then merged into `main`, installed and pushed, as he asked |
| 2026-12-26 | Kyle asked for the sliders, more strategies, colour with pills, and metrics for option traders. Two agents researched and trialled them. Design written, waiting for his yes |
| 2026-12-26 | On Kyle's word ("Build 5.7"), sliders, four more strategies, pills and the monthly plan built, reviewed by an Opus agent, seven faults fixed, and driven in the window. Not merged, installed or pushed |
| 2026-12-26 | On Kyle's word: 5.7 merged into `main` and installed from there. Then pushed, as Kyle asked |
| 2026-12-26 | Kyle asked for a handover to compare several tickers while he's out, and was interviewed for it: all three questions, two currencies, up to eight tickers, watchlists and mixes. It goes ahead of options. Nothing built |
| 2026-12-26 | Kyle said yes to the handover ("do as you will") while he's out, and added: built by a team of Sonnets, with steady reviews of trader experience, design and beginner accessibility |
| 2026-12-26 | 5.8 started on `feat/compare`. The builders stopped once on an account error and were restarted. The engine for two to four tickers is done and checked against a separate rebuild |
| 2026-12-26 | All four stages of 5.8 built by Sonnets and the main session: two to four tickers, five to eight, watchlists, mixes. Three reviewers after every stage, and a fresh Opus on the sums three times. No "blocks" left, and all 11 checks have evidence |
| 2026-12-26 | 5.8 merged into `main` and installed, as Kyle approved in the handover. Not pushed: waiting for him to try it |
| 2026-12-26 | 5.8 pushed, as Kyle asked |
| 2026-12-26 | Kyle called options nice to have, not very useful, so it's parked. He asked for Argus to be a tool an independent AI agent can hunt with, the same as now for people, with strategies that keep evolving. He picked one engine with two doors. Design written, waiting for his yes |
| 2026-12-26 | Kyle asked if the design follows best practice, then for agents to research it. Four did. The first design's exam let too many lucky strategies through, so it was replaced. Kyle: this is machine learning, and the data comes first, chosen by the agent. Development strategy written, waiting for his yes |
| 2026-12-26 | Kyle asked for the data in a single source of truth. A throwaway test of one SQLite file passed, and its design is written, waiting for his yes |
| 2026-12-26 | Kyle approved the data store. [Plan](superpowers/plans/2026-12-26-data-store.md) written. Nothing built |
| 2026-12-26 to 29 | On Kyle's word ("Do what you will while I am out"), 5.9 built by several agents, each part reviewed by another, then two reviews of the whole. It stopped three times for usage limits. The history on GitHub had been tidied meanwhile, so the work was moved onto `exciting-ritchie-gxtbol` without credit lines, as he asked. Not merged or installed |
| 2026-12-29 | Kyle asked for 5.9 to be tested on this Mac, then for its loose ends to be fixed: five tests and the version number, on `fix/5.9-on-mac`. Not installed, merged or pushed |
| 2026-12-29 | On Kyle's word, five tickers collected from the real Yahoo into a copy: 9 downloads, none failed or repeated |
| 2026-12-29 | On Kyle's word, the Argus folder and 5.8 were backed up, 5.9 was installed, and the window was clicked through. Not merged or pushed |
| 2026-12-29 | On Kyle's word, `main` on this Mac was pointed at GitHub's rewritten history, credit lines were taken off three new commits, and 5.9 was merged and installed from the main folder. The old history is in `~/developer/project/project-argus-before-main-fix-2026-12-29.bundle`. Not pushed |
| 2026-12-29 | On Kyle's word: the label that covered the names under a comparison was fixed, 5.9 was installed again, and `main` was pushed |
| 2026-12-30 | On Kyle's word, all 200 tickers were collected into the real data in 17 minutes, with one stop and restart. 199 came in, 189 can be tested. Swiss copies of US shares and Bombay shares have under 2 years of usable prices at Yahoo. Backed up before and after. Next: collect again a day later, and count the rows added |
