# Status

Read this first.

## Now

Argus is being rebuilt as a local pokedex of trading strategies: [design](superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md), [proof](../PROOF.md), [decisions](../DECISIONS.md).

**All three steps are built:** the engine, seven strategies with a luck check, and the Mac app. On `main`, pushed to GitHub on 2026-12-22. Build with `scripts/build-app`, test with `scripts/test`.

The old Bitcoin backtester is at the tag `v3.3-bitcoin`.

## Next version (brainstorm)

On the unmerged branch `brainstorm/next`. On 2026-12-23 Kyle set a new direction: **a picker for modern stocks: search and download any ticker, build a portfolio with an amount of money, give each ticker a strategy from the pokedex, and get bull and bear cases on what to look at.** It's an advisor: pick a ticker, get an opinion with checked reasons, and a plan if Kyle buys anyway. **Start with [the wrapper review](brainstorm/2026-12-23-wrapper-review.md),** which put [the draft design](superpowers/specs/2026-12-23-argus-advisor-design.md) on hold and recommends a new centre: remembering why Kyle bought, and whether it's still true. Kyle hasn't decided. Then [the notes behind it](brainstorm/2026-12-23-portfolio-picker.md). The games in `spike/`, [the handover](brainstorm/HANDOVER.md) and [the one-slot draft](brainstorm/2026-12-23-one-slot-draft.md) are earlier tries that showed what Kyle doesn't want. Parked ideas are in [IDEAS.md](../IDEAS.md).

## Open

- Kyle: a second price source, and a week of use.
- The app runs its engine from the repo at `~/developer/project/argus`. If that folder moves, run `scripts/build-app --install` again.
- Trading costs are guesses, and prices haven't been compared with a second source.

## Decisions

- SwiftUI app, Python engine, saved files between them. Reasons are in the design.
- Strategy settings change only through Claude, at Kyle's request, and each change is logged.
- The forest goes all in or all out. Argus's own sizing left over 96% of the money in cash.

## Timeline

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
| 2026-12-22 | Three Sonnet designers, an Opus 5.6 advisor and two Sonnet builders: runs now have a need and a date, lanes show what each strategy is doing, pauses are clearer, and the review covers the need ([spec](brainstorm/team/SPEC.md)). Kyle played one: the review punished a sensible switch to safety, and blamed strategies for falls before they were held (since fixed; the first isn't). Added the best and worst case to the review, with the news behind them |
| 2026-12-22 | Second design round, five agents: [findings](brainstorm/team/ROUND2.md). One habit beats the game, and the review should judge by the need first. Then Kyle pointed out the drift from Epic Seven, so the workshop came first: a saved portfolio, three slots and a stat sheet. The five changes are still open. Waiting on Kyle to try it |
| 2026-12-23 | Kyle found the workshop too wordy and missing turns, and asked for portfolios as characters with six slots. Four agents designed it, and a second throwaway page, `spike/team.html`, was built: three characters, ten turns, three swaps ([findings](brainstorm/team/ROUND3.md)). Kyle: "its lost its original vision". Longer price history needs downloads Kyle hasn't approved |
| 2026-12-23 | Kyle agreed the vision: a handpicked portfolio with strategies slotted in, a turn being one crisis. Written up in [the handover](brainstorm/HANDOVER.md) for a fresh session |
| 2026-12-23 | Kyle set two objectives: teach building a strategy, and make learning to invest fun. Drafted a one-slot test page, reviewed by three Sonnet subagents: the numbers matched a separate rebuild, and eight design faults were fixed in the draft. Nothing built |
| 2026-12-23 | Game design, education and Opus critic reviews of the one-slot draft. The critic: it drifted, having dropped the picks and the portfolio. On hold until Kyle picks A or B |
| 2026-12-23 | Kyle dropped the crisis game, both A and B: the tries "confirmed what I don't want". New direction: [a portfolio picker](brainstorm/2026-12-23-portfolio-picker.md) |
| 2026-12-23 | Kyle refined it: an advisor that gives an opinion on a ticker, what others say, and a plan if they buy anyway |
| 2026-12-23 | Kyle: Qwen on the Mac collects the facts into files, and Sonnet or Opus writes the recommendation |
| 2026-12-23 | Kyle picked the Argus app, with a facts file per ticker between Qwen and Claude. Next is a small news test, waiting on a yes |
| 2026-12-23 | Kyle set the storage modes: one-off deletes, keep saves a small dated file, compare loads the full picture |
| 2026-12-23 | Kyle set the full loop: a frontier model suggests a strategy and up to four tickers, a Qwen finder checks each, and the facts come back for a verdict |
| 2026-12-23 | News test run: Qwen caught only 5 of 10 contradicted claims, so it failed, and Yahoo's news proved thin. Waiting on Kyle: Sonnet as the checker? |
| 2026-12-23 | Kyle: use Sonnet. It got 60 of 60 on the news test. [Advisor design](superpowers/specs/2026-12-23-argus-advisor-design.md) drafted, waiting on Kyle's approval |
| 2026-12-23 | Kyle asked if it's just a wrapper. Three agents: mostly yes, and the buy range shows no edge. Design on hold; [recommendation](brainstorm/2026-12-23-wrapper-review.md) waiting on Kyle |
| 2026-12-23 | Kyle floated scrapping this and building Argus elsewhere, after a review. [Review](brainstorm/2026-12-23-argus-review.md): sound engine, purpose never settled. Nothing scrapped; waiting on Kyle |
