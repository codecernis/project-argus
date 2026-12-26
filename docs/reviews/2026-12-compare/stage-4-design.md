# Stage 4, round 1: user design and experience

A role-played reviewer (a fresh subagent), word for word.

**Stage 4 design review: no Blocks, four Should fix.** Paths were traced in the code and pictures; nothing in the repo changed.

The app's minimum window is 900×640 (`main.swift`), so the 566 and 418 pictures show sizes a user can't reach.

**Findings**

1. **Should fix. The mix line can't be seen properly when the panel covers the page** (`ComparePage.over`, `Comparing.mixDrawn`).
   - With four tickers, this is any window under about 1000 wide (`mix-4-900`).
   - The dashed line sits behind the scrim and panel, and closing the panel removes it. Range and currency are also blocked while the panel is up.
   - So he can't watch the chart change, or see the mix's line clearly at all.
   - Fix: when there's no room beside, put the mix inline above the chart. Or keep the line after closing, with a removable "Mix" chip.

2. **Should fix. At 900×640 with four tickers, the result is below the fold** (`MixPanel`, `mix-4-900`).
   - Four sliders, the choices and the late-start note push Growth and Worst drop out of sight.
   - He drags a slider and sees no figure change, and by finding 1 no chart change either.
   - Fix: put the two figures above the sliders, or pin them under the warning. A one-line row per slider would also help.

3. **Should fix. The panel goes blank while a newly added ticker is tested** (`MixPanel.answered`).
   - Adding an untested or old-format ticker with the mix open clears `mixed`. `loading` turns false and `testing` starts.
   - No branch matches, so under the switch there is nothing for up to about a minute. The sliders still move and do nothing.
   - Fix: add an `else if c.testing != nil` line, "The mix waits until MU is tested."

4. **Should fix. Weights are lost without a word** (`Comparing.resplit`).
   - Any add, remove or drop resets to equal. Removing by mistake and adding back doesn't restore them, including a saved list's weights.
   - With the panel shut, strategy and reset are lost too. Going to five does the same.
   - Fix: remember the split for each set of tickers while the comparison lives. Keep strategy and reset, and say "Weights are equal again."

5. **Idea. "Try again" is offered where it can't help** (`MixPanel.answered`). "…had lost everything… Choose Leave it alone" will fail the same way every time. Show the button only for failures a retry can fix.

6. **Idea. A watchlist tile gives no sign it holds a mix** (`WatchTile`). Opening it brings up the panel, covering the page when narrow. Add "· mix" to the tile and its VoiceOver label.

Nothing goes against the Decided table.

**The brief's questions**

- **Is the next step obvious?** Yes. Mix sits by Strategies and the sliders are self-explanatory. Mix vanishes at five, and the line under the chips says why.
- **Looks and moves like Argus?** Yes: the same pills, switch, sliders and cards.
- **Crowded, cut off or dead ends?** Findings 1, 2 and 5.
- **Empty, loading, failed, offline?** Loading and engine failure are clear, and old figures dim while new ones come. Testing is the gap (3). I read the offline message in the code but didn't see it pictured.

**What works:** the warning stays pinned, "Each just held" makes the trade-off plain, and late starts are explained on the chart and in the panel. Mix answers took 3 to 23 ms from my data copy, so dragging should keep up. Escape, Back, visiting a ticker's page, Strategies and back, and save/update all hold up in the code.

**Not checked**

- **Arrow keys on the sliders:** my offscreen harness couldn't deliver key presses. `sharing` snaps to 5%, so if macOS steps a slider by less than 3 points per press, the arrows would do nothing. Drive this once in the real window.
- **Closing animation:** `drive/86.png` shows the panel closing behind the cards, but it predates the `zIndex` fix in `9ed1a49`. I haven't seen the fix run.
