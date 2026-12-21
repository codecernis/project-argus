# Status

Read this first.

## Now

Argus is being rebuilt as a local pokedex of trading strategies: [design](superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md), [proof](../PROOF.md), [decisions](../DECISIONS.md).

**Step 1 of 3, the engine, is built** on the unmerged, unpushed branch `feat/engine`. `argus refresh`, `run`, `check` and `new` work on all 11 assets with two strategies. Run them with `uv run argus ...`.

`main` is still the old Bitcoin backtester, also tagged `v3.3-bitcoin`.

## Open

- Kyle: look over step 1, then say go for step 2 (the other five strategies and the luck check).
- Step 3 is the app. The README still describes the old Argus until then.
- The prototype (engine, app, `FINDINGS.md`) is throwaway and is not in this repo. It sits beside this clone, in the Claude session's folder.
- Trading costs are guesses, and prices haven't been compared with a second source.

## Decisions

- SwiftUI app, Python engine, saved files between them. Reasons are in the design.
- Strategy settings change only through Claude, at Kyle's request, and each change is logged.
- The forest goes all in or all out. Argus's own sizing left over 96% of the money in cash.

## Timeline

| When | What |
| --- | --- |
| 2026-02-26 | v3.3, the Bitcoin backtester |
| 2026-12-21 | Yahoo data trial, throwaway prototype, and this design |
| 2026-12-21 | Design approved. Engine planned and built on `feat/engine` |
