# Stage 4, round 1: beginner accessibility

A role-played reviewer (a fresh subagent), word for word.

**Beginner accessibility, stage 4: 0 Blocks, 6 Should fix, 2 Ideas.** Nothing is against the "Decided" table.

**What I first took each part to mean (pictures only):** sliders: how I'd split my money. Just holding: buy and wait. Reset: put the sliders back to the start (wrong). Growth a year / Worst drop: average gain, biggest fall. Today's weights: what the split should be now (wrong). Each just held: all the money in one. Dashed line: my split. "?": it explains dates and costs, but none of the words I didn't know ("weights", "Momentum", "Reset").

**Lines that could read as "split it like this"** (all visible strings in the three files read; none says "buy this"): findings 1 and 2, plus `mix.py`'s "Choose Leave it alone."

1. **Should fix. "Today's weights"** (`MixPanel.swift`). Sliders say 60/40; underneath it says 53/47, or 81/19, and "?" never mentions it. It looks like Argus's answer. Use "Where your split had drifted to by 24 Dec 2026".
2. **Should fix. Starting split.** 35/35/30 looks deliberately chosen. Replace "Always 100% between them." with "Starts as even as 5% steps allow, not a suggestion. Always adds to 100%." In `mix.py`, replace "Choose Leave it alone." with "Only Leave it alone can show this."
3. **Should fix. Keyboard and VoiceOver lose the split** (`Comparing.drag`). Arrow keys work, in 5% steps, but each press re-shares from the last rounded result. With 40/30/20/10, three up and three down on the first gives 40/35/15/10. Twelve each way gives 40/60/0/0. A mouse drag avoids this. (Worked out with a copy of the sharing sum.) Fix: keep the starting weights until a different slider or control changes.
4. **Should fix. VoiceOver announcement** (`Mixed.spoken`). After a slider moves it says "Today NVDA 53%", not the new shares, so the other sliders change silently. Use "With NVDA 60%, 1155.KL 40%: +33% a year, worst drop −34%. By 24 Dec it had drifted to NVDA 53%, 1155.KL 47%." Also: slider label "NVDA" to "NVDA's share"; "How to read this" to "How to read the mix".
5. **Should fix. Three worst drops for NVDA** (`mix-2-1280`): panel −61%, table −64%, "In MYR −59%". I can't tell which is true, and "?" only mentions the chart. Under "Each just held" add "Counted at each day's open, so it differs a little from the table."
6. **Should fix. Late-start note** (`mix-late`, `mix-4`). "because the two years before go on learning" appears even with Just holding, where I chose nothing that learns. Use "Starts June 2022, two years after MP's prices begin. Argus keeps those two years for strategies to learn from, even for Just holding."
7. **Idea. Explain the words behind "?".** Add "Reset means selling some of what grew and buying what lagged, to get back to your sliders.", "Worst drop is the biggest fall from a high point." and a line on the chosen strategy. Opening Strategies closes Mix, so I can't look up "Momentum" while using it.
8. **Idea. Waiting state** (`mix-waiting`). Old figures are only dimmed, to about 2.6:1 for the grey labels and 3.5:1 for the numbers, and VoiceOver isn't told they're old. Show "Working it out" above them and add "old figure" to their labels.

**Checks that passed**
- **Contrast:** normal text is 7.4:1 or better, warnings 13:1, ticker lines 3.8:1 or better, dashed line 12:1.
- **Colour-blindness:** the Mix line is told apart by its dash, its "Mix" tag and its paleness. It stays distinct in simulated deuteranopia, protanopia and tritanopia.
- **Reduce Motion:** the panel only fades, and the pill slide is switched off (read in code).
- **Small text:** mostly 12 pt, readable.

**What works:** "You picked these knowing how they turned out." is plain and always in sight. "Each just held" beside the mix makes the trade of growth for a smaller fall easy to see. Figures and rows have full VoiceOver sentences.

**Not checked:** I didn't run VoiceOver, drive Argus, or test Tab order or Escape in the real window. I opened every kind of picture at 1280 and 418, not the other widths. I didn't run `argus compare`.

**Side effect:** to test the arrow keys I ran my own small SwiftUI slider program (in `/private/tmp/claude-501/s/872361377458/scratchpad/review-beginner`). It made an off-screen window and activated itself, so it may have taken focus briefly. I changed nothing in the repo.

## Second look, after the fixes

**What I'd now take it to mean:** top card: how my split would have done. Sliders: my choice, starting even. Strategy: a buy-and-sell rule, picked with hindsight. Reset: still sounds like resetting the sliders until I open "?". Each just held: all the money in one. "Drifted to": where my split ended up, not advice.

**My findings**
1. "Today's weights": **fixed**.
2. Starting split and "Choose Leave it alone": **fixed**.
3. Arrow keys losing the split: **fixed**. Captures 93–95 return to 40/30/20/10, and my copy of the sum does too.
4. VoiceOver announcement and labels: **fixed** in code, not heard.
5. Differing worst drops: **partly** (below).
6. Late-start note: **fixed**.
7. Words behind "?" (Idea): **partly**. Reset is explained; "Worst drop" and the chosen strategy aren't.
8. Old figures (Idea): **not**; in `IDEAS.md`.

**"Buy this" or "split it like this":** none, in all visible strings in `MixPanel.swift`, `Mix.swift` and `mix.py`.

**New**
- **Should fix:** "so the last day's own move isn't in it" gives the wrong reason for the worst drops. NVDA's −61% against −59% comes from opening versus closing prices; its big fall wasn't on the last day. Use: "Counted at each day's opening price; the table uses closing prices. They can differ by several points."
- **Idea:** "stood out from luck on 0 of 4" is hard to read. Use: "Its timing clearly beat random timing on 0 of these 4 tickers."
- **Idea:** "Anything that fell before then" sounds like tickers. Use: "Any fall before then isn't counted."

I changed nothing and opened no window.

All three were fixed after this.
