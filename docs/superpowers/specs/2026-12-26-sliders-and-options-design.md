# Argus 5.7 and 5.8: sliders, more strategies, colour, and options

Status: **5.7 approved and built** on 26 December 2026. **5.8 (options) is agreed in outline and not started.** Evidence is in the [research](../../research/2026-12-26-options-and-strategies/README.md).

## Why

Kyle, 26 December: add the sliders, find more strategies so it's more robust, add colour to the explanations "with pills etc cause its a bit dull", and add what option traders care about, such as delta and theta.

Still true: no score, no "buy", no advice.

## Approaches

| Question | Picked (the builder's calls) | Turned down |
|---|---|---|
| Where options go | An **Options** pill beside **Strategies**, opening the same panel | Another card among the stock's questions: too much for one card. A page of its own: 5.6 has just joined two pages into one |
| How colour is used | A tint for each question's icon, and pills for states | Coloured cards: loud, and hard to read |
| How to be more robust | Different ideas, a blend, and a stricter luck bar | Many more rules: mostly more lucky winners |
| Order | 5.7, then 5.8, each usable alone | One release: options is mostly new code and data |

## 5.7: sliders, strategies, colour

**Sliders** as in the [earlier design](2026-12-25-sidebar-design.md) (Sliders, One strategy, `argus try`), placed in 5.6's panel as a card under "What does it do?". "Yours" is a dashed line and is never ranked. The card always says how many settings you've tried, and how yours did in the last five years.

**Four strategies,** making nine: Monthly trend (designed before), Average of five, Winter only and Turn of month. Rules and settings as in the research. Monthly trend's slider is as designed. Winter only gets first and last month; Turn of month gets days before and after; Average of five gets none. Each card shows the evidence against it too.

**A stricter luck bar:** 99% of random timings instead of 95%, because nine tries find luck more often than five. Some results now called "unlikely to be luck" will become "could be luck".

**The chart:** nine colours can't be told apart. The best two, worst two, and any chosen strategy keep their colours and get tags at the line ends. The rest are thin and grey until pointed at.

**Colour**
- Each question's icon gets its own soft tint, the same everywhere.
- Pills in the panel: kind (Trend, Dip, Calendar, Steady, Blend), right now (Holding, In cash), luck (Unlikely luck, Could be luck, No better).
- Pills on the stock's cards state facts: "Near its high", "Calmer than usual", "Results in 5 weeks".
- Amber means careful. **Green and red stay for this year's best and worst strategies only,** because on a stock's facts they read as buy and sell. Every pill has words, so colour is never the only sign.

**Buy a bit every month,** from the earlier design, stays in 5.7.

## 5.8: options

The pill shows only when Yahoo has option prices for the ticker. Opening it fetches them; testing a ticker never waits for them.

At the top: Call or Put, Buy or Sell, expiry (starts nearest 35 days) and strike (starts nearest the price). Then five questions:

| Question | Shows |
|---|---|
| **Can I get in and out?** | Gap between buying and selling, contracts traded today and still open. Pill: Easy, Costly or Avoid |
| **How big a move is priced in?** | Expected move by expiry, drawn as a cone on the chart. Implied volatility against how much it really moved |
| **What could I make or lose?** | Cost, break-even, most you can lose, rough chance of profit, and a profit picture for today and for expiry |
| **What moves its price?** | The Greeks in money for one contract, such as "Delta 0.55: about +$55 if the share rises $1" and "Theta: about −$16 a day". Gamma and vega too |
| **What could catch me out?** | Results or a dividend before expiry, early assignment if selling, and unlimited loss on a sold call with no shares behind it |

Behind "more": skew, volatility by expiry, put/call ratio, and IV rank once there's a year of saved figures. Until then it says how many days it has.

**Rules**
- Argus works out volatility and the Greeks itself, from the middle of the buying and selling price. Yahoo's volatility is never shown.
- A binomial tree with cash dividends, since US share options can be exercised early. `^SPX` can't be, so it uses Black-Scholes.
- Interest from `^IRX`, turned into a continuous rate.
- No Greeks when a price is zero or crossed, or the gap is over 25%. It says why.
- The date of the prices is always shown. Outside US hours they're the last ones.
- One volatility figure per ticker per day is saved when Options is opened. Nothing runs in the background.

**Not in it:** max pain, gamma exposure, rho, positions with several options, live updates, orders, and testing option strategies on the past (there are no free old prices).

## Done means

**5.7**
1. A slider on one of a strategy's tested settings gives exactly what the engine's `simulate` gives. A new line within 0.1 s on Apple and 0.25 s on `^GSPC`.
2. `argus check` passes with nine strategies and still catches the planted cheat. The five old ones' returns are unchanged.
3. Every pill's state has a test at its edges. No tags overlap on the 13 saved tickers.
4. Looked at in every size, in the window as well as in pictures.

**5.8**

5. Prices and Greeks match a published worked example, and put and call agree on volatility for AAPL, NVDA, SPY and TSLA within 1 point.
6. MP shows a warning instead of Greeks. Maybank shows no pill. No network shows a plain message.
7. A subagent playing a beginner can say what each Greek means in money.
8. Kyle: one of the traders tries it and says what's missing.

## Left to the builder

Files, field names, exact tints, animation, pill wording within these meanings, and the cut-offs between Easy, Costly and Avoid below 25%.

## The builder's calls worth checking

1. The luck bar rises to 99%.
2. Strategies outside the best and worst two are grey on the chart. That softens 5.1's "one, all or none".
3. Options comes second, as 5.8.
4. No red or green on the stock's own facts.
