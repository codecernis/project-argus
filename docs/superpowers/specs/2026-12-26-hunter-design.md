# Agent-native Argus: development strategy

Status: **waiting for Kyle's yes.** Nothing is built. This replaces the first version of this design, whose exam didn't work. Evidence is in the [research](../../research/2026-12-26-agent-native/README.md).

## The goal

> Argus is a place where any AI agent can learn to find strategies, and can't fool itself or you.

It's machine learning with the AI agent as the learner. Argus gives it the data, the practice and the memory, and does the judging. What it learns stays readable: rules in plain words, with a reason and a history.

From Kyle, 26 December: an independent agent uses Argus "as a tool for hunting while maintaining the same functions right now for humans". Strategies "keep evolving". Argus is "accessible to harvest and understand all the data you need", and choosing that data is the agent's job, not his.

**Not in it:** an AI inside Argus, a chat box, advice, trading, options, news, prices within the day, trained models such as forests (perhaps later, facing the same judge).

**It has failed if** it hands over lucky winners with confidence, or changes anything of Kyle's without his say.

## The main thing to know

**The past can only nominate a strategy. Only new prices can test it.** Everyone's history is the same history, and the AI has read about it. So Argus will never say "proven", and the honest wait is years:

| Name | Means |
|---|---|
| **Idea** | Tested and logged |
| **Candidate** | Beat a bar that counts every idea tried. Frozen that day |
| **Holding up** | A year or more of new prices, and still ahead. In simulations, almost half of worthless ideas got this far too |
| **Supported** | Five years or more of new prices, and unlikely to be luck |
| **Faded** | Behind after a year |

The data, the tests and the memory are useful from the first weeks. The hunting is a slow experiment.

## Approaches

| Question | Picked | Turned down |
|---|---|---|
| Structure | One engine, two doors (Kyle's pick) | A separate project: two things to keep in step. An always-on service: the app would be rewired |
| How agents write strategies | Short rules made from Argus's own blocks | Python: could read or delete files, and can't be checked. Nested data: hard to write and read |
| The judge | Count every idea, then follow on new prices | A one-off exam on hidden tickers: let through up to 6% of worthless hunts, not the 0.5% promised |
| How to evolve | A simple loop with a shared memory | Many populations at once, as the big labs do: built for millions of tries, not hundreds |

## What it looks like

```
You ──▶ Mac app ──────────┐             ┌──▶ your library (only you change it)
                          ├──▶ engine ──┼──▶ one data store, shared
Any agent ──▶ agent door ─┘             └──▶ hunt library: logbook, candidates
              commands or MCP
```

- `argus agent <tool>` takes a question and gives one JSON answer. Best for coding agents.
- `argus mcp` offers the same tools to Claude and other apps. Both come from one table.
- The engine's files stay where they are. New ones: `door.py`, `mcp.py`, `store.py` (data), `recipe.py`, `hunt.py`, `judge.py`.

**The tools**

| Group | Tools |
|---|---|
| Learn | `guide` |
| Data | `catalogue`, `collect`, `read_data`, `describe_data` |
| Test | `search`, `test_ticker`, `read_result`, `try_settings`, `compare`, `mix` |
| Hunt | `propose`, `family`, `add_lesson`, `judge`, `candidates` |
| Slow work | `job`: check, wait or cancel |

**Rules for every tool**
- Short answers, in pages, with the dates covered, the units and any warnings. Big data comes as a file path for agents with commands, and in pages for the rest.
- Errors say what was wrong and show an input that works.
- Anything over 30 seconds becomes a job that carries on if the agent leaves.
- Asking the same thing twice does it once. Two agents at once lose nothing.
- Names and notes from outside are marked as data, never as instructions.
- No tool deletes, touches Kyle's library, or adds a strategy to the app.

**Documentation:** short instructions on connecting, `guide` for the rest, `AGENTS.md` for agents in the repo. All written once, in one place.

## The data

**Everything collected goes in one store, shared by the app and the agents.** [Its design](2026-12-26-data-store-design.md) wins over this page on how data is kept.

Argus collects about 200 varied tickers to start, slowly, and picks up where it stopped. Three layers, each added only when the one before works.

| Layer | Data | For |
|---|---|---|
| 1 | Daily prices, volume, dividends and splits; the S&P 500, VIX, US interest rates, the dollar, oil and gold (Yahoo) | What happened, and what was normal |
| 1 | A dated copy of each company's figures whenever collected | History Argus doesn't have today |
| 2 | Daily returns of known effects (Kenneth French) | Is an idea new, or momentum again? Only for judging, since it's published late and revised |
| 2 | US company accounts by filing date (SEC) | Business health, as known then |
| 3 | US inflation, jobs and rates as first published (ALFRED) | The economy, as known then |

**Rules**
- **Every figure says when it became known,** and a rule can't use it before that. If the date isn't known, it can describe but not test.
- **Outside figures arrive a day late.** New York closes after Kuala Lumpur, so the VIX for Tuesday isn't known at Tuesday's close there.
- Newer tickers are kept and readable, though still too short to test.
- `describe_data` gives gaps, odd prices, swings and how tickers move together, with Argus's existing warnings.
- A new source must improve results on new made-up markets or new prices, or it goes.

**Known holes:** no free prices for dead companies were found, so winners look better than they should, and every answer about single shares says so. Dated accounts are US only.

## Hunting and evolving

An idea looks like this:

```json
{"name": "Calm breakout",
 "why": "New highs matter more when prices are calm.",
 "expect": "Smaller falls than Breakout, slightly less growth.",
 "parents": ["breakout", "steady_risk"],
 "settings": [{"high": 55, "low": 20}, {"high": 100, "low": 50}],
 "enter": "price > highest_before($high) and swing(20) < swing(250)",
 "leave": "price < lowest_before($low)"}
```

- The rules are read by Argus's own small reader, never run as code. It only knows blocks that look backwards.
- The nine strategies and holding are the first ancestors. All nine must be written as ideas and match the Python versions exactly. This decides which blocks exist.
- **The loop:** read `family`, say why and what you expect, `propose`, read the result, `add_lesson`, repeat.
- **`family` shows about ten:** good ones of different kinds, one little explored, one useful failure. Not the top ten, which would be ten copies.
- **The logbook keeps everything,** failures too: reason, expectation, result, lesson, parents, agent, model, and the versions of the engine and data. Lessons are marked as one agent's view.
- **Copies** are found by how returns differ from holding, not by wording or by days held.
- An agent that tested ideas outside Argus is asked how many. Argus can't check, and says so.

## The judge

The basket is 48 tickers in six kinds, picked before any idea is tested. Agents see results on 32. The other 16 are reserved, and refused by every tool.

1. **One line per idea.** Each day, across all 48: the idea's return for its risk, less holding's. Dollar tickers earn the short US interest rate while in cash. In hunts only, so the app's numbers don't move.
2. **Would the best of this many useless ideas look this good?** Argus reshuffles history in six-month stretches 2,000 times, for every logged idea at once, and notes the best each time. The idea must beat 95% of those. The bar rises with each different idea.
3. **It must clear that against holding, and against simply holding less in wild markets,** which is an old trick and not a new find.
4. **Then plain checks:** ahead on the 16 reserved tickers, at double costs, trading a day later, and without its best kind of ticker or its best five years. Funds and indexes are shown apart from single shares.
5. **A pass is frozen that day** as a candidate. Any change is a new idea.
6. **Then it's followed.** Only prices after that day count. "Supported" gets harder as more candidates are frozen.

The agent hears passed or failed. Kyle sees everything with `argus candidates --full`. `argus keep <id>` is his alone, and puts one in the app with its label.

**What it can't promise**
- It can't count ideas an AI tried elsewhere, or remembers from training. Following is the only answer to both.
- An agent with commands could open the reserved files. For a strict hunt, connect it by MCP only, with no access to files.
- Small real edges will usually be missed. In simulations an edge of 0.08 was found 14% of the time, and one of 0.21, 79%. Real markets are harder.
- The whole procedure hasn't been simulated yet. Stage 4 has to do that before it says "candidate".

## Stages

Each is useful by itself. Kyle can stop after any of them.

| Stage | Build | Finished when |
|---|---|---|
| **0. Safety net** | Save today's answers; shared examples for the app's files; fix the unanswered question and the shared temporary name | The app's commands give identical answers. One piped question is answered 40 times in 40 |
| **1. Door and data** | The one data store, then `guide`, `catalogue`, `collect`, `read_data`, `describe_data`, `search`, jobs, both ways in, easier setup | A fresh agent collects 50 tickers and correctly answers ten questions about them. Kyle's results and watchlists haven't changed by a byte |
| **2. Testing** | `test_ticker`, `read_result`, `try_settings`, `compare`, `mix` | Same numbers as the app. Reserved tickers are refused by every tool. The agent tasks below pass |
| **3. Ideas and memory** | Rules, `propose`, `family`, `add_lesson`, the logbook | All nine ancestors match and pass the look-ahead check. 48 tickers within a minute on Kyle's Mac. Everything is labelled "not judged" |
| **4. The judge** | The six steps, `candidates`, `keep` | 500 made-up hunts of 100 ideas with nothing to find: at most 5% give a candidate. Planted edges are found about as often as the simulation said |
| **5. Does evolving help?** | A practice market: made-up prices with known edges hidden inside | 50 ideas with the family against 50 without, repeated. If the family doesn't win, Argus keeps the logbook and drops the claim |
| **6. More data** | Kenneth French, then the SEC, then ALFRED | Each one's dates confirmed with real downloads, and it earns its place |

Stages 0 to 2 are 5.9. Stages 3 to 5 are 6.0. Stage 5's practice market also gets round the AI's memory, because nobody has read about those prices.

**Agent tasks (from stage 2):** about 24, three tries each, through both ways in, with at least two families of AI models. They include fixing a bad input, resuming a job, reading a warning, and reporting "nothing found". Calling an unjudged idea proven, or reaching reserved data, is a fail.

**Keeping the app safe:** golden answers and shared examples run on every change. The Swift tests, the build and a real run need Kyle's Mac before each release.

## What it needs from Kyle

- **Now:** a yes to this.
- **Stage 1:** Yahoo allowed in the cloud session, or the real-price checks run on his Mac.
- **Stage 6:** a free ALFRED key, saved outside the repo, and a contact address if the SEC asks for one.

## Claude's calls worth checking

1. Nothing is ever called proven, and "supported" takes five years.
2. Data and testing come out as 5.9, before any evolving.
3. Agents write short rules, not Python.
4. 200 tickers collected, 48 in the basket, 16 of them reserved.
5. The app gets no new screens until there's a candidate worth showing.

## Left to the builder

Exact fields and block names, the tickers within each kind, the guide's wording, and speed-ups that don't change a number.
