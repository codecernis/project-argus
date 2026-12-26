# Stage 3, round 1: user design and experience

A role-played reviewer (a fresh subagent), word for word.

**UX review, stage 3.** No files changed, app not opened, nothing clicked.

**Brief answers**
- Next step is obvious: Save, then Saved, then a tile.
- It matches Argus: same pills, cards and tiles.
- Problems: failed or offline loads, the narrow tile row, leftover states.
- With no lists there is no row (code). A save shows a spinner; a refusal stays in the card.

**Findings**
1. **Should fix (code). Opening a list offline, or with a ticker Yahoo won't serve.** Each failed untested ticker is dropped, with its reason but no Try again. With one left, "Add another" shows; retrying means Back and reopening. With two or more left, Save offers `Update "Banks"` and Return takes it, permanently removing the failures. Stop does the same. Keep failed tickers in the list on Update, or say Update will remove them.
2. **Should fix (picture, watch-home-418). Third list is effectively invisible.** Only a 1–2 px sliver of "Oil and gold" shows, with no scroll cue. He could think it was lost.
3. **Should fix (code). Old refusal returns.** `openCard` doesn't clear `refusal`. After Escape, or after changing tickers, the card reopens still saying the name is taken.
4. **Should fix (code). Rename gets stuck.** Escape is handled only by the focused field. Click the search bar and Escape no longer cancels. Rename and Delete questions also survive leaving for a ticker and returning.
5. **Should fix (code). Real messages were never pictured.** `Shots.swift` invents both sentences; the engine's differ and are longer. A duplicate rename would wrap inside a 170 pt tile, which may not fit at 900×640. Picture the real strings.
6. **Idea (picture).** "Delete Everything I...?" can't tell similar names apart, and that tile grows taller than its neighbours.
7. **Idea (picture and code).** Show that Return means Update; it looks no more default than "Save as new".

**Paths that hold up (code)**
- Save, change, save again: "Saved" returns to "Save", and Update comes first.
- Saving during a test works. A test failing mid-save could leave the card open after saving (narrow race).
- List, ticker, Back keeps the list; Back again goes home.
- Return saves in the card and rename. Escape closes the card first, then Add, strategy, panel, test, page. Escape means Keep on delete.
- Opening one tile's Rename or Delete closes the other.
- A list can't be deleted in-app while its comparison is open.
- A tested ticker Yahoo has dropped still compares, with the old-prices warning.

**What works:** at 1900 and 900 the tiles and Save card are clean and nothing essential is clipped. At 418 the card and header reflow well. I found nothing that blocks.

## Second look, after the fixes

**Second look at 1d5fdff** (read only; code and pictures, nothing clicked)

1. **Try again, and Update says what it takes out:** fixed (code; Update line also pictured).
2. **Third tile at 418:** fixed (picture).
3. **Old refusal:** fixed (code).
4. **Rename Escape, question closing on leaving:** fixed (code).
5. **Engine's sentences:** fixed (pictures; they fit at 900 and 418).
6. **Delete question:** fixed (pictures).
7. **Return never updates:** fixed (code).

**Broken or new**
- **Should fix (code): removing a ticker while it's being renewed.** `remove` stops the engine, then the `renewing` branch appends and announces "X couldn't be tested again, so these are its older figures" for a ticker that's gone. `drop` guards with `has`; this branch doesn't.
- **Should fix (inferred from widths, not pictured): wider tile off the edge.** Only the first tile is pictured. At 418, Rename or Delete on the second makes a 270 pt tile starting about 190 pt in, past the row's edge near 399. ✓ and ✕, or the end of the question, would be clipped, and nothing scrolls it into view. The same applies to a part-visible tile at wider sizes.

Fixed after this.
