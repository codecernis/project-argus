# Argus 5.6: one page, with strategies in a panel on the right

Status: **agreed with Kyle on 26 December 2026**, from a clickable sketch. It replaces the layout in the [Strategies page design](2026-12-26-strategies-page-design.md), which was built and which Kyle tried the same day. That page's explanations, sources, keywords and chart stay.

## Decided by Kyle

- One page. No tabs.
- A **Strategies** pill at the top right opens a panel on the right, and everything else moves left, so the page is full.
- Four cards at the top of the panel: the best two in green, the worst two in red.
- Under them a search bar that finds a strategy by name, by numbers such as `>20%` or `20<`, or by both.
- Then a list.
- **Return is this year's profit** (YTD). It ranks the cards and the list, and it's what the search compares.

## The builder's calls

| Call | Why |
|---|---|
| The year is the one the prices end in, counted from the last close of the year before, as the chart's YTD is | One meaning of YTD in the app |
| Worst drop in the list and the search is this year's too | Two numbers side by side should cover the same time |
| Just holding is said above the cards and stays at the top of the list | Green means best of the strategies, not better than holding |
| Opening the panel turns the chart to YTD, and closing it puts the range back unless it was changed | Or the lines and the list would disagree |
| The strategies are drawn only while the panel is open, and only those the search finds | It replaces the Hide button and the names under the chart |
| Choosing one shows its explanation in the panel, with a way back. Its cards still cover the whole test | A year is too short to judge a rule by, and the luck check needs all of it |
| No cards with fewer than four strategies | They'd be both best and worst |
| `20<` is "20 is less than it". Numbers are compared as shown, rounded | As designed on 25 December |
| Where there's no room beside the page, the panel slides over it | Under about 800 points wide |
| Escape goes back from the strategy, then closes the panel, then the full chart, then the page | |

**A limit to say out loud:** early in January, "this year" is a few days, and the order is mostly noise. The panel says which dates it covers.

## The search

| Typed | Means |
|---|---|
| `>14`, `> 14%`, `14<`, `>14 returns` | Made more than 14% this year |
| `drop<30` | Its worst drop this year was smaller than 30%. `drop<-30` is read as `drop>30`, the way drops are shown |
| `10<return<16` | Between |
| `>holding`, `drop<holding` | Against just holding |
| `breakout >10`, `>5 drop<20` | Both. A space, a comma, `+` and `and` all do |
| `=` `>=` `<=` `≥` `≤` | As they look |

Words are looked for in the name and in what the strategy does. A half-typed sum filters nothing and says what's missing.

## Not in it

Sliders, tags at the line ends, clicking a line, and new strategies. They stay in 5.7.

## Done means

1. This year's profit and worst drop match a separate calculation on every saved ticker.
2. Every row of the search table has a test, and so do half-typed and nonsense ones.
3. Pictures looked at of a share, a fund and a coin, closed, open, searching and one chosen, at 1280 by 860, 900 by 640, 566 and 418 wide.
4. Driven in the real window: the pill, a card, a row, the search, back, and each Escape.
5. All earlier tests pass, and no Python file changes.
