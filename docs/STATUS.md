# Status

Read this first.

## Now

**Argus 5, a rewrite, is on the unmerged, unpushed branch `rewrite/walk-forward`** in `~/developer/project/argus-brainstorm`. A simple walk-forward engine for any ticker, with a one-screen Mac app: [design](superpowers/specs/2026-12-23-walk-forward-design.md), [plan](superpowers/plans/2026-12-23-walk-forward.md). `main` still holds the strategy pokedex, and the installed app still runs it.

**Works:** engine, app and all tests (`scripts/test`). Tried on 11 real tickers; the look-ahead check passes on SPY, 1155.KL and BTC-USD.

## Left to do

1. Two outside checks were started and paused when usage ran out: one rebuilds the numbers without reading the engine, one tries to break it (branch `check/breaker`, no fixes in it). Run them again, and fix what they find.
2. README, `PROOF.md`, `DECISIONS.md`, `CHECKS.md` and `IDEAS.md` still describe the old version or are missing.
3. The app says "6.7 years" in one line and "6.6 years" in its note for CL=F. Round both the same way.
4. Try a live window by hand: typing, Stop, Remove, 900x640.
5. Ask Kyle before merging. After a merge, run `scripts/build-app --install` from `~/developer/project/argus`.
6. Tidy up: worktrees in the session's scratchpad, and branches `rewrite/data`, `rewrite/engine`, `rewrite/app`, `check/breaker`.

The earlier brainstorm (games, picker, advisor) is on `brainstorm/next`, unmerged and unpushed.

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
| 2026-12-23 | Kyle chose a simple walk-forward engine for any ticker, as a rewrite of the whole repo, built by several agents. Engine and app built and joined; outside checks and docs still to do |
