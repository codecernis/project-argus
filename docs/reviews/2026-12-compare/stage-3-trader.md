# Stage 3, round 1: trader experience

A role-played reviewer (a fresh subagent), word for word.

**Would I use it?** Yes, as a shortcut to my three sets, but not yet as a weekly check. Tickers and currency come back. Range resets to 5Y (the ranking's strategy resets too). Prices are whatever was saved at each ticker's last test; opening a list retests only missing or old-format results.

**Checked:** NVDA 141.83, MU 760.19 and SPY 740.23 match the saved `prices.csv` closes of 24 Dec 2026. In a scratch `ARGUS_HOME`, save, the duplicate-name refusal (despite capitals), lowercase tickers, currency, delete and check behaved. I didn't run the app or a damaged file, and didn't recalculate growth.

**Findings**

1. **Should fix.** `Watching.save`, `Comparing.load/stop`. If a listed ticker is left out (test failed, offline, or Stop), the card still offers "Update". Return on the empty name field takes it (from the code). That overwrites the list without the ticker, with no confirmation or undo, and drops any mix. The pill reads "Save" rather than "Saved", which invites the press. I'd lose a ticker because Yahoo had a bad minute.

2. **Should fix.** Weekly return: after 7 days each ticker gets "Open it and test again". With three to eight tickers that means open, test, Back, repeated, with no "test all". I'd go to my broker's watchlist instead.

3. **Should fix.** Price row: an older close is converted at the newest saved exchange rate (`compare.py`, `rates`). Up to 6 days there's no stale warning, only the chart's end date, so "RM591.02" reads as today's ringgit price when it may match no day. Date the price beside it.

4. **Idea.** The open comparison never shows the list's name, only "Saved". With three similar lists I can't tell which I'm in.

5. **Idea.** Tiles omit currency (tooltip and VoiceOver only), so the same tickers in USD and MYR look alike.

6. **Idea.** `watch-damaged` and `watch-refused` show made-up wording that differs from the engine's. Also, the engine's damaged notice says how many lists survived, not how many were lost.

**What I'd misread:** "Saved" as meaning the view is saved, including range. The card's "not the results" does say prices aren't kept.

**What works:** saving is quick, delete asks and says results stay, duplicate names are refused, and a list's currency doesn't overwrite my usual one.

## Second look, after the fixes

From reading `cb4a682` and two new pictures (update-900, delete-566). I didn't run the app or the tests.

1. **Fixed.** Return only saves a new name. Update states what it changes, and "Try … again" brings back left-out tickers.
2. **Fixed.** One press retests all the old ones. Offline, the engine reuses saved prices and exits successfully, so you get its "Couldn't reach Yahoo" note rather than "couldn't be tested again". That is still honest.
3. **Fixed.** A close older than the newest close or rate gets "On <date>".
5. **Fixed.** Tiles show the currency.
6. **Fixed.** The damaged and refused pictures now use the engine's wording. The lost-list count I mentioned is still not given (idea).

**Broken by the fixes**

- **Should fix:** in `Comparing.test`, removing the ticker that is being retested stops the engine. The new `renewing` branch then adds "X couldn't be tested again, so these are its older figures: …" for a ticker no longer on screen, and VoiceOver says it. The old path was protected by `drop`'s guard. Add `has(ticker)` to this branch.

Fixed after this.
