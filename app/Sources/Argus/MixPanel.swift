import ArgusCore
import SwiftUI

/// Money split between two to four tickers, and what that would have done. The warning and the two main figures stay put while the rest scrolls, so a drag shows what it does.
struct MixPanel: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let r: Compared

    var body: some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Mix").serif(20, .semibold).accessibilityAddTraits(.isHeader)
                Text("You picked these knowing how they turned out.").fontWeight(.semibold).whole().textSelection(.enabled)
            }
            if c.mixTrouble == nil { figures(c.mixed) }
            ScrollView {
                if let split = c.split {
                    VStack(alignment: .leading, spacing: Space.figures) {
                        sliders(split)
                        choices(split)
                        answered(split)
                    }.frame(maxWidth: .infinity, alignment: .leading).padding(.bottom, Space.edge)
                }
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private func sliders(_ split: Watchlist.Mix) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(zip(c.picks, split.weights).enumerated()), id: \.element.0.id) { i, pair in
                let (pick, share) = pair
                Drag(name: pick.ticker, value: "\(share)%", now: Double(share), low: 0, high: 100, step: 5, tint: pick.color, move: { c.drag(i, to: $0) }, held: { c.slide(i, $0) }, called: "\(pick.ticker)'s share")
                    .help("\(pick.ticker)'s share of the money, in steps of 5%. The others make room")
            }
            quiet(split.weights == equally(split.weights.count) ? "An even start, not a suggestion. Always adds to 100%." : "Always adds to 100%.")
        }.padding(Space.figures).card(14)
    }

    private func choices(_ split: Watchlist.Mix) -> some View {
        let all = [("hold", "Just holding")] + (r.grid?.strategies.map { ($0.id, $0.name) } ?? [])
        let now = all.first { $0.0 == split.strategy }?.1 ?? split.strategy
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Strategy").foregroundStyle(Theme.subtext).lineLimit(1).fixedSize().accessibilityHidden(true)
                Menu {
                    Picker("Strategy", selection: Binding(get: { split.strategy }, set: { c.use(strategy: $0) })) { ForEach(all, id: \.0) { Text($0.1).tag($0.0) } }.pickerStyle(.inline).labelsHidden()
                } label: {
                    HStack(spacing: 6) { Text(now); Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)) }
                }.menuStyle(.button).menuIndicator(.hidden).buttonStyle(Pill()).fixedSize()
                    .help("One rule for all of them: when to hold, and how much").accessibilityLabel("Strategy").accessibilityValue(now)
            }
            if split.strategy != "hold" { quiet("You're picking this strategy knowing how it did, too.\(c.mixFresh ? c.mixed?.luck.map { " " + $0 } ?? "" : "")") }
            Choices(all: [(true, "Reset every January"), (false, "Leave it alone")], now: split.reset,
                    label: { $0 == "Leave it alone" ? "Leave it alone: never touch the parts" : "Reset every January: put each part back to its weight" }) { c.use(reset: $0) }
                .help("Put the weights back each January, or never touch them")
                .accessibilityElement(children: .contain).accessibilityLabel("Each January").accessibilityValue(split.reset ? "Reset every January" : "Leave it alone")
        }
    }

    @ViewBuilder private func answered(_ split: Watchlist.Mix) -> some View {
        if let trouble = c.mixTrouble {
            VStack(alignment: .leading, spacing: Space.figures) {
                warning(trouble)
                Button { c.ask() } label: { Label("Try again", systemImage: "arrow.clockwise") }.buttonStyle(Pill()).help("Ask for the figures again")
            }.padding(Space.figures).frame(maxWidth: .infinity, alignment: .leading).card(14)
        } else if let mix = c.mixed {
            VStack(alignment: .leading, spacing: Space.figures) {
                if let note = mix.note { warning(note).font(.system(size: 12)) }
                held(mix)
                drifted(mix)
                explained("compare-mix", "\(mix.converted ? "In \(mix.currency)" : "In their own currency"), \(day(mix.from)) to \(day(mix.to)).", mix.help(reset: split.reset), called: "the mix")
            }
            // The old answer stays while a new one is on its way.
            .opacity(c.mixFresh ? 1 : 0.45).animation(Motion.fade, value: c.mixFresh)
        } else if let t = c.testing {
            quiet("The mix waits until \(t.ticker) is tested.")
        } else if c.mixWaiting || c.loading {
            VStack(spacing: 12) { ProgressView().controlSize(.small); quiet("Working it out") }.frame(maxWidth: .infinity).padding(.vertical, 24)
        }
    }

    /// The same height with or without an answer, so nothing under it jumps.
    private func figures(_ mix: Mixed?) -> some View {
        HStack(alignment: .top, spacing: 12) {
            ForEach(mix?.figures ?? [("Growth a year", "…"), ("Worst drop", "…")], id: \.0) { name, value in
                VStack(alignment: .leading, spacing: 2) {
                    quiet(name)
                    Text(value).font(.system(size: 20, weight: .semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.7).textSelection(.enabled)
                }.frame(maxWidth: .infinity, alignment: .leading).accessibilityElement(children: .ignore).accessibilityLabel("The mix. \(name): \(value == "…" ? "not worked out yet" : value)")
            }
        }.padding(.horizontal, Space.figures).padding(.vertical, 10).card(14).opacity(c.mixFresh ? 1 : 0.45).animation(Motion.fade, value: c.mixFresh)
    }

    private func drifted(_ mix: Mixed) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            quiet(mix.drifted)
            Chips {
                ForEach(Array(zip(mix.tickers, mix.today)), id: \.0.ticker) { part, share in
                    HStack(spacing: 6) {
                        Named(ticker: part.ticker, color: c.color(part.ticker), size: 12)
                        Text(weight(share)).monospacedDigit()
                    }.padding(.trailing, 10).fixedSize().accessibilityElement(children: .ignore).accessibilityLabel("\(part.ticker) had drifted to \(weight(share)) of the mix")
                }
            }
        }.padding(Space.figures).frame(maxWidth: .infinity, alignment: .leading).card(14)
    }

    /// Each ticker on its own, over the same days.
    private func held(_ mix: Mixed) -> some View {
        let yearly = mix.annual != nil
        return VStack(alignment: .leading, spacing: 10) {
        Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 8) {
            GridRow {
                Text("Each just held").serif(15, .semibold).gridColumnAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading).accessibilityAddTraits(.isHeader)
                Text(yearly ? "A year" : "Growth"); Text("Worst drop")
            }.foregroundStyle(Theme.subtext)
            Divider().overlay(Theme.surface)
            ForEach(mix.tickers, id: \.ticker) { t in
                let growth = percent(yearly ? t.annual ?? t.growth : t.growth)
                GridRow {
                    Named(ticker: t.ticker, color: c.color(t.ticker), size: 12).frame(maxWidth: .infinity, alignment: .leading)
                    Text(growth); Text(percent(t.drop))
                }.accessibilityElement(children: .ignore).accessibilityLabel("\(t.ticker) just held: \(growth)\(yearly ? " a year" : " growth"), worst drop \(percent(t.drop))")
            }
        }.font(.system(size: 12)).monospacedDigit().lineLimit(1)
            quiet("Counted at each day's open, so the last day's own move isn't in it. That can differ from the table by several points.")
        }.padding(Space.figures).card(14)
    }
}
