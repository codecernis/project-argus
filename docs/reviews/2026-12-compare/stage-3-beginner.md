# Stage 3, round 1: beginner accessibility

A role-played reviewer (a fresh subagent), word for word.

**Beginner accessibility, stage 3.** From the pictures and code only; nothing was run.

**What it said to me (before the spec)**
- "Your watchlists": groups I saved to look at again.
- "…": change one.
- "Save": remembers these tickers and the currency.
- "Update X": replaces X with what's on screen.
- "Save as new": leaves X alone and makes another.
- "Keep": don't delete. But "Keeps the tickers…" uses the word differently.
- "Its tickers and results stay": stay where? I don't know what "results" are.
- Damaged message: a file broke, something was rescued. "Sound" lists read oddly.

**Answers:** "Watchlist", "ticker" and "results" are unexplained, with no **?** nearby. I first took "watchlist" to mean Argus would watch prices for me. **No line sounded like "buy this."**

**Findings**
1. **Should fix. Focus is lost** (`Watching.swift` WatchTile, SaveCard). Delete asks, but nothing focuses Delete or Keep, or announces the question. After rename, Keep, Delete, Save or Escape, nothing returns focus. Keyboard and VoiceOver users must find their place again.
2. **Should fix. Return can silently overwrite** (`SaveCard.onSubmit`). Open a list, remove a ticker, press Save, then Return with the name empty: the original is replaced. Nothing marks Update as the Return action, and there's no undo.
3. **Should fix. The pictures show sentences the app doesn't say** (`Shots.swift`, watch-damaged and watch-refused). The engine (`watch.py`) says "Your watchlists file was damaged, so Argus kept it as … and started a new one with the 3 lists it could still read" and 'You already have a watchlist called "Banks".' The real wording is better but unpictured.
4. **Should fix. The delete question can be ambiguous** (watch-delete). The name is cut to 13 characters and the tickers disappear, so two "Everything I…" lists look identical.
5. **Should fix. Small targets:** message × is 20×18; rename ✓ and × are 20×24, 4 apart, with opposite effects; "…" is 24×20.
6. **Idea.** "Saved" with a tick, then offering "Update", looks contradictory (watch-update). VoiceOver's "Saved as X, button" doesn't say it opens anything.
7. **Idea.** "The lists stay tested; only this grouping goes" would be clearer than "Its tickers and results stay."
8. **Idea.** The Save card isn't marked modal, so VoiceOver can wander behind it.

For finding 7, more exact wording: "Only the list goes. Its tickers stay tested."

**What works:** "Keeps the tickers and the currency, not the results" sets expectations. Controls have specific VoiceOver labels, tiles read in full, and save, rename, delete and refusals are announced. Main text contrast is strong, Escape is handled, and the new card respects Reduce Motion.

**Not verified:** Tab reaching "…" (likely needs macOS Keyboard navigation on), actual focus and Escape behaviour, and keyboard scrolling of the tile row.

## Second look, after the fixes

From `git show 1d5fdff` and the new pictures; nothing was run.

1. **Partly.** The delete question is announced, Keep takes focus, and "…" gets it back after rename or Keep. After its card closes, Save gets VoiceOver focus only (`@AccessibilityFocusState`), not keyboard focus. After Delete, focus is still lost.
2. **Fixed.** Return only saves a new name, and Update says what it changes ("Takes out TSLA.").
3. **Fixed.** The pictured sentences match the engine's.
4. **Fixed.** Longer name plus tickers.
5. **Fixed.** All 28×28, and nothing collides in the pictures.
6. **Fixed.**
7. **Fixed.**
8. **Fixed** in code; VoiceOver behaviour unverified.

The card's new sentence is clear.

**Broken by the fixes:** nothing I could find in what I read or saw.

**Left over**
- Should fix: focus after Delete, and keyboard focus back to Save.
- Idea: Update's VoiceOver label omits what it changes; add that as its hint.

**Unverified:** that focus actually lands on the "…" menu, and that moving to Keep doesn't cut off the announcement.

**Advice:** no new line sounds like it.

Fixed after this.
