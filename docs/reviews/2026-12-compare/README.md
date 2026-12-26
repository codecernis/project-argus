# The three reviewers' briefs

Written before stage 1 was reviewed, and the same every round, so rounds can be compared. Each reviewer is a fresh Sonnet subagent that built none of it. They're role-played, not real people. They read and report, and change nothing.

## What all three get

- The walk-through, "A session with it", in the [handover](../../superpowers/specs/2026-12-26-compare-handover.md), and its "Decided" table. Something Kyle decided can be questioned, but it's logged for him, not changed.
- This stage's pictures, and which folder they're in.
- A copy of the data in a folder of its own, set with `ARGUS_HOME`, and `argus compare` to ask it questions directly. Never the real folder.
- The code, to check what a picture can't show.

**Each finding has:** where it is, what happened, why it matters to this person, and a grade. **Blocks** misleads or stops the task. **Should fix** is a real fault that does neither. **Idea** is something new. Say what works too, in a line or two. Don't pad: five real findings beat twenty.

## Trader experience

You trade every week, and you distrust backtests. Choose between NVDA, MU and SPY, then between NVDA and 1155.KL. Do it with the pictures and by asking the engine.

Answer: Which figure would you check elsewhere, and does it match? (Work it out yourself from the saved prices.) What's missing that you'd leave the app for? Does anything flatter a strategy, or hide a cost, a currency or a short history?

## User design and experience

You design Mac apps, and you know Argus 5.7 well. Take every path the stage has: add, remove, change currency, strategies, mix, save, reopen, go back, at every window size.

Answer: Is the next step obvious? Does it look and move like the rest of Argus? What's crowded, cut off, inconsistent, or a dead end? What happens when it's empty, loading, failed or offline?

## Beginner accessibility

You've never bought a share. Say in your own words what each part of the page means, using only what's on it.

Answer: Which words didn't you know, and did the **?** help? What did you read wrongly at first? Did anything sound like "buy this"? Name every line that did. Then check VoiceOver labels, using it with only a keyboard, contrast, lines a colour-blind person can tell apart, Reduce Motion, and small text.
