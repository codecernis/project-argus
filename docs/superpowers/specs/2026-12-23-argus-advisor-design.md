# Argus advisor

Status: **on hold, not approved.** [A review](../../brainstorm/2026-12-23-wrapper-review.md) found the buy range has no edge and most of the rest is a wrapper. Nothing built. How we got here: [the notes](../../brainstorm/2026-12-23-portfolio-picker.md).

## Why

Kyle wants a second opinion before buying something: a blunt friend who has done the homework, says what they think, shows what others say, and then helps anyway if Kyle goes ahead. Today's Argus tests strategies on eleven fixed funds. It can't look at NVDA, doesn't know what Kyle holds, and has no opinion.

**The key word is "recommend".** Here it means: an opinion whose reasons were checked against sources, with every number worked out by code. It doesn't mean a prediction, and it isn't licensed advice. The screen says so once, in small print.

## Using it

Kyle hears about NVDA, opens Argus and types "nvidia". They pick it from the matches. About half a minute later (a guess, to be measured):

```
NVDA · NVIDIA                              "I'd wait."
You'd be doubling up: 40% of what you hold already moves with this.

BULL                                  BEAR
✓ Sales are still growing    [src]    ✓ Export rules are tightening  [src]
? Rivals aren't catching up           ✗ Insiders are selling         [src]

OTHERS   38 of 45 analysts say buy · latest headlines ▸

IF YOU BUY ANYWAY
Buy between  $__ and $__   Entry  $__   Now $__, above the range
Strategy     Steady risk: worst drop here 31%, just holding 66%
Watch        Earnings 25 Feb · a close below $__

              [ Forget it ]   [ Keep ]   [ I hold this ]
```

Everything above is made up. ✓ is backed up, ✗ contradicted, ? not found. Kyle presses Forget it, and the prices and news are gone. One line stays: the date, price and verdict.

## Decided by Kyle

- An advisor with an opinion, in a blunt and friendly voice. Not a game: no turns, scores or crises as levels.
- Any ticker, downloaded when asked for.
- For each ticker: verdict, what others say, buy range, entry, bull and bear case, strategy, what to watch, judged against what they hold.
- It lives in the Argus app. The strategy pokedex stays, and feeds it.
- Storage: one-off looks are deleted, kept ones leave a small dated file, comparing loads the full picture.
- Up to four tickers at once, one finder on each, then one model compares them.
- In the end a frontier model suggests a strategy and tickers, and the finders check them.
- Sonnet does the checking. Qwen failed the test.

## What the tests showed

Same ten Yahoo news items about NVDA, five shuffled runs of each set of six claims:

| | Qwen 3.5 9B | Sonnet |
| --- | --- | --- |
| Six claims, five times | 25 of 30 | 30 of 30 |
| Contradicted ones among those | 5 of 10 | 10 of 10 |
| Six new claims, half of them contradicted | not run | 30 of 30 |

Sonnet took 3 to 7 seconds a call. The command line reported 1.2 to 1.5 US cents a call at list price. On a Claude plan it uses up allowance instead. `--model sonnet` picked `claude-sonnet-5-5`.

One ticker, one day, short items. Enough to choose Sonnet, not to trust it blindly.

## How a look works

| Step | Who | Sees | Gives |
| --- | --- | --- | --- |
| 1. Gather | Code | Yahoo | Prices, company figures, analyst counts, headlines, dates |
| 2. Argue | Opus | Ticker, name and the figures. **Not the news** | Three bull and three bear claims that can be checked |
| 3. Check | Sonnet, once per ticker | Claims, figures and news | Each claim: backed up, contradicted or not found, with a quote and source |
| 4. Work out | Code | Prices | Range, entry, strategy results, overlap |
| 5. Decide | Opus | Steps 2 to 4, and holdings as percentages | Verdict: Look closer, Wait or Pass, with up to 40 words why |

- Step 2 doesn't see the news. Otherwise it would copy claims out of it, and checking them would prove nothing.
- Code rejects any quote that isn't word for word in its source, and marks that claim not found.
- Step 5 may not state a number that wasn't handed to it. Code checks, asks once more, then shows the figures without the opinion.
- Contradicted claims stay on screen. "Pass" on everything is a fine answer.
- News is untrusted text. The models get no tools, and must answer in a fixed format.

### The numbers

All of these are Claude's proposals. The rules are simple so they can be explained; none is proven to find good prices, and the app says so.

- **Range:** from the lowest close of the last 63 trading days, to halfway between that and the highest.
- **Entry:** the latest close if it's inside the range, otherwise the top of the range, shown as "above the range".
- **Watch level:** a close below the 63-day low. Also the next earnings date.
- **Strategy:** the seven are tested on the ticker with the engine's own walk-forward test. It shows the one with the smallest worst drop among those invested at least half the time, beside just holding, with the share of random timings it beat. It says a strategy **"earned its place"** only at 99% or more. Six of the seven can be scored that way, so with a 90% bar about 47% of tickers would get a winner by luck alone. At 99% it's about 6%, if the six were independent. Most tickers will have no winner, and the app says so.
- **Overlap:** how closely the ticker's daily moves over the last year match each holding. "Moves with" means a correlation of 0.7 or more. The percentage shown is the share of the portfolio in those holdings.
- Trading cost for new tickers is guessed at 5 basis points one way.
- Under two years and two days of prices: no strategy section, and it says why.

## Sources

| Need | From | Checked? |
| --- | --- | --- |
| Ticker search, prices | Yahoo, through `yfinance` | Yes, in use |
| Headlines | Same | Yes. Thin: ten items covered six hours |
| Sales, profit, cash flow | Same, quarterly statements | **No.** The call exists. First job in step 1 |
| Analyst counts, earnings dates | Same | **No.** Same |

If Yahoo's company figures turn out poor, the next choice is filings from the US regulator. It asks callers for a contact address, so that needs Kyle's say, and it only covers companies that file there. Funds have no sales, so their claims are about what they hold and how they've behaved.

## Storage

Under `~/Library/Application Support/Argus/advisor/`, apart from today's `prices/`. All saved prices there share one fingerprint, so adding a ticker would mark every existing result out of date.

| File | Holds | Lives |
| --- | --- | --- |
| `session/` | Prices, news and working files | Emptied on Forget it, on quitting, and at the next start in case of a crash |
| `kept/NVDA.json` | Dated looks: claims, verdict, figures, and the quotes and links behind them | Until Kyle deletes it |
| `portfolio.json` | Ticker, shares, currency | Until changed |
| `verdicts.jsonl` | One line a look: date, ticker, price, verdict | Always. Claude's addition, so the advisor can be judged later |

- Target: under 20 KB for each kept look.
- Portfolio tickers keep one price copy, not ten.
- "I hold this" asks for the number of shares and also keeps the look.
- Comparing reads the kept files and downloads prices again.
- Nothing here ever goes in git.

## Privacy

Yahoo sees which tickers are looked up. Claude sees tickers, and in step 5 the holdings as percentages. Money amounts and share counts never leave the Mac.

## Approaches

| | Trade-off |
| --- | --- |
| **A. Argus app, a facts file in the middle (Kyle's pick)** | Each step can be checked or swapped, and Hermes can read the files later. Most to build |
| B. Hermes chat runs everything | No new screens. A small model decides what to fetch, and portfolios are hard to see in chat |
| C. One Claude call does it all | Simplest. Nothing checks its reasons, and it could make up numbers |

## Fitting it in

- **Engine:** a new command, `argus look NVDA [AMD ...]`, which writes the facts file. It reuses `entry()` in `src/argus/results.py` with an `Asset` made on the spot, and the download and checks in `src/argus/prices.py`. `ASSETS` stays as it is. Results carry a fingerprint of the engine's code, so new engine files make Argus test everything again once, about a minute.
- **Claude:** through the `claude` command already on the Mac, with the flags that were tested: `-p --safe-mode --strict-mcp-config --no-session-persistence --tools "" --system-prompt --json-schema --output-format json`. No key to store. An app opened from Finder may not find it, so the build script records its path, as it does for the engine.
- **App:** a third page, **Advisor**, shown first. Strategies and Compare stay. It runs the engine and reads files, as now.
- **When something fails:** no network, no Claude or no allowance left each get one plain sentence. The numbers still show without the opinion.

## Build order

Stop for Kyle after each.

1. **One ticker in the terminal.** Try the company figures first, then the five steps. Kyle looks up three tickers they know well.
2. **The Advisor page,** with Forget it and Keep.
3. **Portfolio:** holdings, overlap, and verdicts that use them. Holdings in different currencies are converted at Yahoo's rate.
4. **Up to four compared:** finders run side by side. A story that hits several tickers counts once, as a shared risk. "None of them" is an allowed answer.
5. **Suggestions:** Opus proposes a strategy and up to four tickers, which then go through the same checks. The screen says where they came from, and that a model leans towards famous past winners.

## Not in this version

Placing trades or linking a broker. Predicting prices. Alerts. Checking by itself in the background. Changing strategy settings. Qwen. Finders with different jobs. Games. Hermes access, though the files are made to be readable by it.

**It has failed, even if it runs, if** it shows a number no code worked out, backs a claim with a quote that isn't in the source, hides a contradicted claim, or leaves files behind after Forget it.

## Done means

- [ ] A made-up news set with at least 40 claims, a third of each kind: at least 95% right overall and no contradicted claim marked backed up. The text is written by us, because Yahoo's can't go in the repo.
- [ ] A planted fake quote and a planted fake number are both caught by tests.
- [ ] The range, entry, overlap and strategy results match a separate script on three tickers.
- [ ] After Forget it, a crash and a quit, `session/` is empty and only the verdict line remains.
- [ ] A test reads exactly what is sent to Claude, and finds no money amounts or share counts.
- [ ] Looking up tickers leaves today's strategy results untouched.
- [ ] A look at one ticker takes under a minute, and four under two.
- [ ] Network off, Claude missing, unknown ticker and a newly listed company each show their sentence.
- [ ] Every screen looked at, wide and narrow.
- [ ] Kyle: ten real looks. Did it tell you something you didn't know? Did you trust it too much?

Whether its verdicts are any good can't be known at the start. `verdicts.jsonl` is for that: after some months, compare each verdict with what SPY did over the same time. Until then the app claims nothing.

## Left to the builder

File layout inside the facts file, prompt wording, chart use, progress wording, and how the Advisor page is drawn, within the sketch above. A mockup comes before step 2.
