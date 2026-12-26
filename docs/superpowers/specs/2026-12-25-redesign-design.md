# Argus 5.4: symbols, pictures and polish

Kyle, 2026-12-25: "Looking for a redesign of Argus, reference Asteria and look into adding more graphical icons and modernising the interface". Then, on the direction below: "Loop for symbols and pictures, run agents to find ways to make it less word heavy etc and smoother with the Apple polish like Asteria".

**For:** Argus should be nicer to open and quicker to read at a glance, and say the same things as before. (An assumed reading. Kyle was asked to correct it and didn't.)

**"Less word heavy", made testable:** on a freshly opened share, at most half the words that 5.3 showed, with every removed sentence one click away.

## Decided by Kyle
- Asteria is the reference.
- Both symbols (labels) and pictures (drawn from the figures).
- Fewer words, and smoother.
- Build it without stopping for a mockup.

## What changes
- **Opening:** the joke in Asteria's serif. Recent tickers become tiles, each with its price line, name and latest price.
- **The stock:** a symbol for each question. Figures that suit it get a small picture. The sentence and "How to read this" go behind a **?**, except where hiding one would mislead.
- **Strategies:** a symbol each, and bars for the return and worst drop against just holding.
- **Chart:** a soft fill under the price, and a smooth change between date ranges.
- **Throughout:** pill controls, no stock grey buttons, and Asteria's four movements. Reduce Motion turns them into short fades.

## Not in it
The engine and its numbers. Themes and settings. Company logos (trademarked, and they'd have to be downloaded). A score, or advice. Anything from the old 5.4 (cards, filter, sliders, tags), which becomes 5.5: both rebuild the same sidebar, so this goes first.

**It has failed, even if it runs, if** a picture is read wrongly by a beginner, a colour reads as "buy" or "sell", a caution past reviewers asked for is no longer seen, or a key press waits for an animation.

## Using it
Aina opens Argus and sees Apple's tile with its line. She clicks it. The page slides in. Down the side are seven questions, each with a symbol and a short answer. She opens "How rough is the ride?" and sees a dip and how long it took to climb back. She doesn't know what "yearly swing" means, so she presses its **?**. She can say what could go wrong without reading a paragraph.

## Approaches
| Way | Trade-off |
| --- | --- |
| **Symbols and pictures, with words behind a ? (picked)** | Most work, and each picture has to be read rightly |
| Symbols and styling only | Quick, but an icon beside a wall of text leaves the wall |
| Apple's own Charts and stock controls | Less code, but stock controls are what looks out of place beside Asteria |

## Done means
1. The word count above, counted by a test. (Met at the opening holding time. The longer ones miss it: see [PROOF.md](../../../PROOF.md).)
2. Every picture tested at its extremes: losses, over 100%, one year only, never recovered, missing figures.
3. Every screen looked at, at 900 by 640 and 1280 by 860, on a share, a bank or foreign share, a loss-maker, a commodity and an index.
4. All of 5.3's tests still pass, and the engine is untouched.
5. A fresh agent playing a beginner reads the pictures correctly. What it gets wrong is changed.
6. Keyboard and VoiceOver reach everything they did before.
