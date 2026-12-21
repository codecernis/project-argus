# Status

Read this first.

## Now

`main` is still the old Bitcoin backtester (v3.3). Argus is being redesigned as a local pokedex of trading strategies. The design is a draft waiting for Kyle's approval: [design](superpowers/specs/2026-12-21-argus-strategy-pokedex-design.md), on the unmerged branch `docs/argus-v4-design`.

## Open

- Kyle: approve or change the design.
- The prototype (engine, app, `FINDINGS.md`) is throwaway and is not in this repo. It sits beside this clone, in the Claude session's folder.
- Trading costs are guesses, and prices haven't been compared with a second source.

## Decisions

- SwiftUI app, Python engine, saved files between them. Reasons are in the design.
- The forest goes all in or all out. Argus's own sizing left over 96% of the money in cash.

## Timeline

| When | What |
| --- | --- |
| 2026-02-26 | v3.3, the Bitcoin backtester |
| 2026-12-21 | Yahoo data trial, throwaway prototype, and this design |
