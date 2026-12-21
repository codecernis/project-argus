# Status

Read this first.

## Now

Argus is being rebuilt as a local pokedex of trading strategies: [design](superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md), [proof](../PROOF.md), [decisions](../DECISIONS.md).

**All three steps are built:** the engine, seven strategies with a luck check, and the Mac app. On `main`, pushed to GitHub on 2026-12-22. Build with `scripts/build-app`, test with `scripts/test`.

The old Bitcoin backtester is at the tag `v3.3-bitcoin`.

## Open

- Kyle: say where the repo should live. This clone is in a temporary Claude session folder, and the app runs its engine from wherever the repo is.
- Kyle: a second price source, and a week of use.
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
| 2026-12-21 | Strategies, luck check and app built, on Kyle's word to run through without stopping |
| 2026-12-22 | Three agents checked the outcome: the numbers matched an independent rebuild, and 17 faults were found and fixed over two rounds ([CHECKS.md](../CHECKS.md)) |
| 2026-12-22 | On Kyle's word: `feat/app` merged into `main` |
| 2026-12-22 | Replayed on top of the renamed history on GitHub (another session renamed the old commits on 2026-12-21). Same files, new commit ids; the working branches are gone because `main` holds all of it |
| 2026-12-22 | On Kyle's word: `main` and the tag `v3.3-bitcoin` pushed |
