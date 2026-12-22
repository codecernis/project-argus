# Third design round: turns, characters and six slots

2026-12-23. Kyle found the workshop "too word heavy" and said it was "missing the turn based aspect". Their idea: "Think portfolio swaps as characters and they have 6 set pieces we can change based on it, the set pieces should be where investments go such as commodities etc". Three Sonnet agents (turns, slots, data) and one Opus agent (a rival design).

## What was built
`spike/team.html`, a separate throwaway page. Three characters (Striker, Allround, Guard) with six equal slots each. Eight pieces: US, small, world and emerging shares, long bonds, gold, commodities, cash. $50,000 to $70,000 in ten six-month turns, a 25% fall limit, three swaps. The reveal names the years, compares you with each character alone, and shows what each swap added and how often that swap pays.

- Gear locks during a run: all three designers wanted it.
- Benched characters' results stay hidden until the end, to discourage chasing.
- Two marks, goal and fall. Judging by the goal alone makes gambling look good.
- Slots take anything. The slots agent's fixed jobs made builds easier to read, not better.
- The tech fund and Bitcoin are left out: tech looks best only because we know it won, and Bitcoin prices start in 2014.

## Habits, on the starting gear
190 starts, from `node spike/team.test.js habits`. Starts overlap, so these aren't odds. Falls are measured at month ends.

| Habit | Goal | Fall kept | Both |
| --- | --- | --- | --- |
| Never swap, Striker | 72% | 56% | 49% |
| Never swap, Allround | 59% | 100% | 59% |
| Never swap, Guard | 26% | 100% | 26% |
| Random | 46% | 86% | 43% |
| Last turn's best | 66% | 89% | 62% |
| Down 10%, Guard | 38% | 100% | 38% |
| Goal reached, Guard | 64% | 100% | 64% |
| Same, and Striker if behind at half | 75% | 94% | 69% |

The last one is the best habit found again, as in round two. Chasing did not fail here.

## Data
Saved prices for all eight pieces start in 2006: only about four separate five-year runs, so years will be recognised. The data agent says monthly prices for seven kinds could reach 1972 with six downloads (French library, FRED, World Bank, AQR, Nareit). AQR and Nareit have strict terms, and file sizes weren't shown. Nothing was downloaded and Kyle hasn't been asked file by file. Month-end prices hide quick crashes: 2020 was a 34% fall for US shares day to day, 19% at month ends.

## Not settled
- The build screen scores use the same years the runs replay, so gearing is partly hindsight.
- No tax or inflation. A 0.1% fee per swap.
- Whether it's fun: only Kyle can say.
