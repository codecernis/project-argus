# Argus 5.2: a dry opening

Kyle, 2026-12-25: "Want it to look more like an LLM chat bot style, so its just a bunch of funny snarks… and a large search bar for tickers". Then, on a working mockup: "Argus is meant to become a fun thing for me to open. Appreciate it if the humour is dry and financially coded. All your calls are correct, think a library of jokes referencing financial crisis etc would be nice so it has permutations of jokes".

**For:** making Argus fun to open. It replaces the search and waiting pages of the [5.1 window](2026-12-23-search-and-price-design.md). The result page and the engine don't change.

## Opening
- A joke, then one large search bar. The exchange and type menus sit inside the bar, with a round arrow button that does what Return does.
- Below it: the last four tickers tested, newest first, and "See all". With nothing tested yet, four to start with.
- Typing puts the matches there instead. Choosing an exchange or type lists its biggest names.
- "See all" lists every tested ticker, with remove buttons and the count of lucky results. Escape closes it.
- The bar stays where it is throughout.

## Waiting
A joke that changes every 1.8 seconds, the ticker, the engine's real progress in small text, and Stop.

## Jokes
- Dry and about finance: crises, collapsed companies, manias, slow recoveries.
- Templates with slots, such as "{firm} had a ticker too." Every combination is written out by code, and each must read well and be true.
- None repeats until all have been shown, even between launches. The same template doesn't come up twice in a row while others are left.
- Only about the past and about markets. Never on results, warnings or errors, and never a view on the ticker being tested.
- A fixed list, offline. No AI, and nothing that looks like you can chat to it.

## Approaches
1. **Templates with slots, in the app (picked by Kyle).** Many lines from a short list, and every one can be checked.
2. A flat list: simplest, but runs dry sooner.
3. A model writing them: endless, but slow, and it would get history wrong.

## Plan
1. `ArgusCore/Jokes.swift`: `Joke`, `Jokes.greetings`, `Jokes.waits`, and `Deck`, which deals them. Tests: no slot left unfilled, no duplicates, short enough to fit, no repeats until the end, across a relaunch.
2. `Home.recent(_:)` in `Results.swift`: newest results first, by when the file was saved. Test: order, and a missing file.
3. `Views.swift` and `Model.swift`: the two pages.
4. Look at it in pictures at both window sizes, then drive the real window.

## Done means
1. It opens on a joke, one large bar and recent tickers.
2. Every joke fits at the smallest window, and none repeats until all are shown.
3. Searching, the menus, arrow keys, Return, removing and Stop still work.
4. `scripts/test` passes, and results are untouched.
