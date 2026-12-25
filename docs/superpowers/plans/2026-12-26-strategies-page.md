# Strategies Page (5.6) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the Strategies tab the stock tab's layout, with the list hidden behind a button and sourced explanations below the chart.

**Architecture:** `Detail` draws one chart block for both tabs and swaps only what's under it. Fixed wording, sources and keyword meanings live in `ArgusCore` as plain data, so tests can hold their limits. The list becomes an overlay driven by one new flag on `Model`.

**Tech Stack:** Swift 6.2, SwiftUI, macOS 15, Swift Testing. No new packages.

**Spec:** [2026-12-26-strategies-page-design.md](../specs/2026-12-26-strategies-page-design.md)

## Global Constraints

- No Python file changes, and no engine number changes.
- At most 60 words showing in a card before anything is opened. No unexplained term.
- Copy every rule, "works", "struggles", meaning, source line and URL exactly from the spec's tables.
- Existing colours, fonts, `Space` values and `Motion` only. No red or green verdicts, ticks or medals. No advice.
- Cautions (`placed(r.notes).strategies` and `r.failed`) are always on the page, not only in the list.
- Test command: `scripts/test`. Swift only: `swift test --package-path app -Xswiftc -plugin-path -Xswiftc "$(xcode-select -p)/usr/lib/swift/host/plugins/testing"` (drop the flags if that folder doesn't exist).
- Commit on `feat/strategies-page`. No push, merge or install without Kyle's word.

## Review Focus

1. A strategy Kyle wrote himself has no guide: three cards, no empty card, no crash (Task 1 test, Task 3 picture).
2. A ticker where every strategy failed, or none ran: the reasons are on the page and the key is absent, not an empty row (Task 3).
3. Escape pressed with several things open: one layer closes per press, in order (Task 1 test).
4. A window tiled to 566 wide: the key wraps, the list fits, no button is pushed off (Tasks 2 and 4 pictures).
5. Test again while a strategy is chosen and the list is open: the new result opens with no stale list or missing strategy (Task 4).

## Files

| File | Job |
| --- | --- |
| Create `app/Sources/ArgusCore/Guide.swift` | Rules, whens, sources, keyword meanings |
| Create `app/Tests/ArgusCoreTests/GuideTests.swift` | Limits on that wording, Escape order |
| Modify `app/Sources/ArgusCore/Layout.swift` | One chart height, list width, Escape order |
| Modify `app/Sources/Argus/Detail.swift` | One layout, key, button, overlay |
| Modify `app/Sources/Argus/Strategies.swift` | The list as a panel; `StrategyAbout` becomes cards |
| Modify `app/Sources/Argus/Questions.swift`, `Explain.swift` | Share the card and columns; clickable keywords |
| Modify `app/Sources/Argus/Model.swift`, `Shots.swift` | `listing` flag, Escape, new pictures |

---

### Task 1: The wording and the rules, in the core

**Files:** Create `Guide.swift`, `GuideTests.swift`. Modify `Layout.swift`, `CoreTests.swift`.

**Interfaces — Produces:**

```swift
public struct Source: Sendable { public let title, by, says: String; public let url: URL }     // by: "Brock, Lakonishok and LeBaron, 1992"
public struct Guide: Sendable { public let rule, works, struggles: String; public let sources: [Source] }
public struct Word: Sendable { public let title, meaning, from: String; public let url: URL }  // from: "Fidelity"
public let guides: [String: Guide]      // by strategy id: breakout, buy_the_dip, momentum, moving_average_cross, steady_risk
public let words: [String: Word]        // breakout, rsi, momentum, average, volatility, drop, test
public func wordKeys(in text: String) -> [String]       // keys of its [shown](argus:key) links, in order
public func plain(_ text: String) -> String             // the text with link marks removed
public enum Layer: Sendable { case list, chart, strategy, page }
public func closes(listing: Bool, full: Bool, chosen: Bool) -> Layer
public func listWidth(window: Double) -> Double         // min(400, window - Space.edge * 2)
public func chartHeight(window: Double) -> Double       // replaces chartHeight(window:beside:); the 0.33 and 360 stay
```

Keywords in a `rule` are written `[RSI](argus:rsi)`.

- [ ] **Step 1: Write the failing tests** in `GuideTests.swift`

```swift
import Foundation
import Testing
@testable import ArgusCore

private func count(_ s: String) -> Int { plain(s).split(whereSeparator: \.isWhitespace).count }
private let ours = ["breakout", "buy_the_dip", "momentum", "moving_average_cross", "steady_risk"]

@Test func everyStrategyHasAGuideWithTwoSources() {
    #expect(guides.keys.sorted() == ours)
    for g in guides.values { #expect(g.sources.count == 2 && Set(g.sources.map(\.url)).count == 2) }
    #expect(guides["my_idea"] == nil)
}

@Test func theCardsStayShort() {
    for g in guides.values {
        #expect(count(g.rule) <= 22)            // with the engine's description, 31 at most, and 7 for the setting, this makes 60
        #expect(count(g.works) + count(g.struggles) <= 50)
        #expect(g.sources.map { count($0.says) }.reduce(0, +) <= 50)
    }
    for w in words.values { #expect(count(w.meaning) <= 25) }
}

@Test func everyKeywordIsExplained() {
    for g in guides.values {
        #expect(!wordKeys(in: g.rule).isEmpty)
        for k in wordKeys(in: g.rule) { #expect(words[k] != nil) }
    }
    #expect(words["drop"] != nil && words["test"] != nil)
    #expect((guides.values.flatMap(\.sources).map(\.url) + words.values.map(\.url)).allSatisfy { $0.scheme == "https" })
}

@Test func linkMarks() {
    #expect(plain("[RSI](argus:rsi) scores rises.") == "RSI scores rises.")
    #expect(wordKeys(in: "[RSI](argus:rsi) and [momentum](argus:momentum)") == ["rsi", "momentum"])
    #expect(wordKeys(in: "None here (at all).") == [])
}

@Test func escapeClosesOneThingAtATime() {
    #expect(closes(listing: true, full: true, chosen: true) == .list)
    #expect(closes(listing: false, full: true, chosen: true) == .chart)
    #expect(closes(listing: false, full: false, chosen: true) == .strategy)
    #expect(closes(listing: false, full: false, chosen: false) == .page)
}

@Test func theListFits() {
    #expect(listWidth(window: 1280) == 400 && listWidth(window: 566) == 400)
    #expect(listWidth(window: 400) == 400 - Space.edge * 2)
}
```

In `theChartIsAThirdOfTheWindowAtMost`, drop the `beside: true` line and the `beside:` arguments.

- [ ] **Step 2: Run the Swift tests.** Expected: they don't compile, "cannot find 'guides' in scope".
- [ ] **Step 3: Implement** the interface above. Copy the text and URLs from the spec. `Layout.swift` keeps a temporary `chartHeight(window:beside:)` forwarding to the new one so the app still builds; Task 2 removes it.
- [ ] **Step 4: Check the 31-word claim** the first limit rests on:

```bash
.venv/bin/python -c "
import importlib.util,glob
for f in sorted(glob.glob('strategies/*.py')):
    s=importlib.util.spec_from_file_location('s',f); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
    for c in vars(m).values():
        if isinstance(c,type) and c.__module__=='s' and getattr(c,'description',None): print(len(c.description.split()), c.name)"
```

Expected: five lines, none over 31. If one is, tighten that strategy's rule, not the Python.
- [ ] **Step 5: Run the Swift tests.** Expected: all pass.
- [ ] **Step 6: Commit** `feat: strategy guides, sources and keyword meanings`

### Task 2: One layout for both tabs, with the key

**Files:** Modify `Detail.swift`, `Layout.swift`, `Questions.swift`, `Shots.swift`.

**Interfaces — Consumes:** `chartHeight(window:)`. **Produces:** `Columns` (no longer private); `struct Key: View { let r: TickerResult; @ObservedObject var m: Model }`; `struct Flow: Layout` (left to right, wrapping, 8 apart); in `Detail`, one `lines` block used by both tabs and a `below` builder that switches on `m.tab`.

- [ ] **Step 1:** Rework `Detail.page` to `lines`, then `below`. `lines` is the chart at `chartHeight(window: window.height)`, then `Key` (Strategies tab only, and only if `r.strategies` isn't empty), then `caption`. For now `below` on Strategies is `StrategyList` then `StrategyAbout`, stacked. Full chart mode shows the key too. Remove the temporary `chartHeight(window:beside:)`.
- [ ] **Step 2:** Build `Key`: a `Pill`-sized button per strategy in `ranked` order, with `symbol(strategy:)` in `color(_:in:)` and the name. It calls `m.pick(s.id)`. The chosen one has the `Theme.raised` background and `.isSelected`; when one is chosen the others drop to `Theme.subtext`. Accessibility label: "Show only Breakout", or "Show every strategy" on the chosen one.
- [ ] **Step 3:** Prove the chart doesn't move. Add shots `T-stock` and `T-strategies` at 900 by 640 and 566 by 1067 where missing. Build with `swift build --package-path app`, run `app/.build/debug/Argus --shots "$OUT" AAPL,SPY`, and look at each pair. Expected: the chart card's four edges are at the same pixels on both tabs, at all three sizes. At 566 the key wraps and every button is in view.
- [ ] **Step 4:** Run `scripts/test`. Expected: every line says `ok`.
- [ ] **Step 5: Commit** `feat: the same chart on both tabs, with the strategies named under it`

### Task 3: The cards

**Files:** Modify `Strategies.swift`, `Questions.swift`, `Explain.swift`, `Detail.swift`, `Shots.swift`.

**Interfaces — Consumes:** `guides`, `words`, `wordKeys`, `Columns`. **Produces:**

```swift
/// A card that opens and closes: the stock questions' header, taken out of `Questions.chapter`, which now uses it.
struct Fold<Content: View>: View { init(_ title: String, _ short: String, symbol: String, on: Bool, toggle: @escaping () -> Void, @ViewBuilder content: () -> Content) }
extension Explains { func worded(_ text: String, in card: String) -> some View }      // on `Explains`, in Explain.swift
struct StrategyCards: Explains { m, r, s: Strategy }        // replaces StrategyAbout
struct StrategyIntro: Explains { m, r }                     // when nothing is chosen
struct Cautions: Explains { m, r }                          // strategy notes and failures
```

- [ ] **Step 1:** Extract `Fold`. The stock tab's pictures must look the same before and after.
- [ ] **Step 2:** `worded` renders the marked text with `AttributedString(markdown:)`, keywords underlined in `Theme.text`. An `OpenURLAction` catches the `argus` scheme and toggles `m.open["word/\(card)/\(key)"]`; anything else returns `.systemAction`. Each open word shows below the text in the existing `answer` box style: its meaning, then `Link("Read more at \(word.from)", destination: word.url)`.
- [ ] **Step 3:** `StrategyCards`, in `Columns`, all open, keyed `"\(s.id)/<card>"` in `m.open`:

| Title | Short line | Symbol | Inside |
| --- | --- | --- | --- |
| What does it do? | `s.name` | `symbol(strategy: s.id)` in its colour | `s.description`, the rule, "Setting in use: …" when `s.windows.last` has one |
| When does it work? | "And when it struggles" | `cloud.sun` | `fact("Works when", …)`, `fact("Struggles when", …)` |
| How did it do here? | "\(r.from.prefix(4)) to \(r.through.prefix(4))" | `chart.xyaxis.line` | Today's small chart and its caption with **test** as a keyword; `against(s, r.hold)`; "Its [worst drop](argus:drop) was X, against Y for just holding."; "What the test did last, …" |
| Could it be luck? | "Against random dates" | `dice` | `luckText(s.luck)` |
| Where does it come from? | "Others tested rules like this" | `books.vertical` | Per source: `Link` with the title, `quiet(by)`, `says`. Then `quiet("They tested their own versions, not Argus's exact rule.")`. For Buy the dip add "No academic study of this one was found." |

  With no guide, cards two and five are left out and the rule is skipped.
- [ ] **Step 4:** `StrategyIntro`: a card with `truth(r)`, then "A strategy is a fixed rule for when to hold it, and how much. Choose one under the chart to see how it works, or open Strategies to compare them." With no strategies, only `truth(r)`.
- [ ] **Step 5:** `below` on Strategies becomes `Cautions`, then `StrategyCards` or `StrategyIntro`. `StrategyList` leaves the page and has no way to open until Task 4.
- [ ] **Step 6:** Add shots: `T-one-ID` for every strategy at 1280 by 2000, `T-small-one` tall enough to see all cards, and `T-words` with every keyword open. Also one made in code with a strategy id of `my_idea`, and one with `strategies` empty and `failed` filled in. (`TickerResult.failed` and `Strategy.name` are `let`; make `failed` `var`. `id` already is.)
- [ ] **Step 7:** Look at them for AAPL, SPY and a coin or future (BZ=F). Expected: no card over 60 words before a keyword is opened, nothing cut off, three cards for `my_idea`, and the failure reasons in sight.
- [ ] **Step 8:** Run `scripts/test`. Expected: all `ok`. **Commit** `feat: strategies explained in cards, with sources`

### Task 4: The list slides over

**Files:** Modify `Model.swift`, `Detail.swift`, `Strategies.swift`, `Shots.swift`.

**Interfaces — Consumes:** `closes`, `listWidth`. **Produces:** `Model.listing: Bool` (`@Published`, false).

- [ ] **Step 1:** In `Model`: `pick` also sets `listing = false`. Changing `tab`, `show(_ found:)` and `back()` set it false. `escape()` switches on `closes(listing: listing, full: full, chosen: tab == .strategies && selected != nil)`.
- [ ] **Step 2:** In `controls`, first in the row and only on Strategies: `Button` with `Label("Strategies", systemImage: "sidebar.left")`, `Pill()`, help "Compare every strategy", accessibility label "Open the strategy list". It sits in the same `ViewThatFits`, so it shrinks to its symbol where it's tight.
- [ ] **Step 3:** In `Detail.body`, wrap what's below the header in a `ZStack(alignment: .topLeading)`. When `m.listing`: a `Theme.base.opacity(0.6)` layer that closes on click, then `StrategyList` in a `ScrollView`, `listWidth(window: window.width)` wide, `.card(14)` with the reading label's shadow. It slides in from the leading edge with `Motion.glide`, or only fades when `Motion.reduced`. What's behind is `.accessibilityHidden(m.listing)`. `StrategyList` drops its `width` parameter and uses 84-point cells.
- [ ] **Step 4:** Add shots `T-list` (1280), `T-small-list` (900 by 640), `T-tiled-list` (566 by 1067) and `T-full-list`. Look at them. Expected: every name and both bars readable, and the last row reachable.
- [ ] **Step 5:** Drive the built app on a **copy** of the data (`ARGUS_HOME` set to a scratch folder), so Kyle's results aren't touched: open the list, choose one, reopen, click outside, reopen, Escape; then full chart, list and a chosen strategy together, with three Escapes and a fourth to leave. Press Test again with a strategy chosen. Expected: one layer closes each time, and the retest opens cleanly.
- [ ] **Step 6:** Run `scripts/test`. Expected: all `ok`. **Commit** `feat: the strategy list slides over the page`

### Task 5: Prove it and write it down

**Files:** Modify `PROOF.md`, `DECISIONS.md`, `CHECKS.md`, `README.md`, `docs/STATUS.md`, `pyproject.toml`, `uv.lock`.

- [ ] **Step 1:** Open all 14 link addresses in the built-in browser. Expected: each is the page named in the spec. Replace any that isn't, in the spec and `Guide.swift`, and say so.
- [ ] **Step 2:** `git diff --stat main -- '*.py'`. Expected: nothing.
- [ ] **Step 3:** Set the version to 5.6.0, run `uv lock --offline`, then `scripts/build-app`. Expected: "Built dist/Argus.app". Don't install.
- [ ] **Step 4:** Fill in `PROOF.md` against the spec's "Done means", with what wasn't checked. Log calls in `DECISIONS.md` and faults found in `CHECKS.md`. In `STATUS.md`, move the parked cards, filter, sliders and tags to 5.7.
- [ ] **Step 5: Commit** `docs: proof for 5.6`, add the daily note entry, and ask Kyle to try it.
