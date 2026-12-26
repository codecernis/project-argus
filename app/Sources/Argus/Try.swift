import ArgusCore
import SwiftUI

/// A slider with its name and value above it.
struct Drag: View {
    let name, value: String, now, low, high, step: Double, tint: Color, move: @MainActor @Sendable (Double) -> Void
    /// Taken hold of, or let go.
    var held: (Bool) -> Void = { _ in }
    /// Its name read aloud, when the one drawn isn't enough.
    var called: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) { quiet(name); Spacer(minLength: 8); Text(value).fontWeight(.semibold).monospacedDigit() }.accessibilityHidden(true)
            // Given a step, macOS draws a tick for every one.
            Slider(value: Binding(get: { now }, set: move), in: low...max(high, low + step), onEditingChanged: held).controlSize(.small).tint(tint).labelsHidden()
                .accessibilityLabel(called ?? name).accessibilityValue(value)
                .accessibilityAdjustableAction { move(min(high, max(low, now + ($0 == .increment ? step : -step)))) }
        }
    }
}

/// A strategy's sliders, and how your settings did beside the tested ones.
struct TrySettings: View {
    @ObservedObject var m: Model
    let r: TickerResult, s: Strategy

    var body: some View {
        let values = m.values(s), yours = m.yours(s)
        VStack(alignment: .leading, spacing: Space.figures) {
            ForEach(Array(zip(s.sliders, values).enumerated()), id: \.offset) { i, pair in
                Drag(name: pair.0.name, value: pair.0.said(pair.1), now: Double(pair.1), low: Double(pair.0.low), high: Double(pair.0.high), step: Double(pair.0.step), tint: color(s)) { m.drag(s, i, to: $0) }
            }
            if let trouble = m.attemptTrouble { warning(trouble).font(.system(size: 12)) }
            if let yours {
                table(yours)
                Text(attemptText(yours, hold: r.hold, tries: max(1, m.tries.count), ticker: r.ticker)).whole().textSelection(.enabled)
                Button { m.reset(s) } label: { Label("Put them back", systemImage: "arrow.uturn.backward") }.buttonStyle(Pill())
            } else if m.attemptTrouble == nil {
                quiet("Drag one, and your version joins the chart as a dashed line.")
            }
        }.onAppear { m.again(s) }
    }

    private func table(_ a: Attempt) -> some View {
        let h = r.hold, t = s.measures, some = { (v: Double?) in v.map(percent) ?? "" }
        let rows = [("Made a year", percent(h.measures.annual), percent(t.annual), percent(a.annual)), ("Worst drop", percent(h.measures.drop), percent(t.drop), percent(a.drop))]
            + (h.recent == nil ? [] : [("Last 5 years, a year", some(h.recent), some(s.recent), some(a.recent))]) + [("Right now", "In", inText(s.now.position), inText(a.position))]
        return Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 7) {
            GridRow { Text("").gridColumnAlignment(.leading); Text("Holding"); Text("Tested"); Text("Yours").foregroundStyle(color(s)) }.foregroundStyle(Theme.subtext)
            Divider().overlay(Theme.surface)
            ForEach(rows, id: \.0) { row in
                GridRow { Text(row.0).foregroundStyle(Theme.subtext).frame(maxWidth: .infinity, alignment: .leading); Text(row.1); Text(row.2); Text(row.3).fontWeight(.semibold) }
                    .accessibilityElement(children: .ignore).accessibilityLabel("\(row.0): holding \(row.1), tested \(row.2), yours \(row.3)")
            }
        }.font(.system(size: 12)).monospacedDigit()
    }
}

/// The same amount every month, whatever the price. Not a strategy, since it adds money, so it's never ranked.
struct MonthlyPlan: View {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        let coin = coin(r), key = "plan", on = m.open[key] ?? (m.horizon == .longer)
        Fold("Buy a bit every month", "\(money(Double(m.monthly), coin)) a month for \(m.years) year\(m.years == 1 ? "" : "s")", symbol: "calendar.badge.plus", tint: Tint.teal, on: on, toggle: { m.open[key] = !on; if !on, m.plan == nil { m.planAgain() } }) {
            Drag(name: "Each month", value: money(Double(m.monthly), coin), now: Double(m.monthly), low: 50, high: 1000, step: 50, tint: Tint.teal) { m.monthly = Int(($0 / 50).rounded()) * 50 }
            if let p = m.plan {
                if p.most > 1 { Drag(name: "For how long", value: "\(m.years) year\(m.years == 1 ? "" : "s")", now: Double(m.years), low: 1, high: Double(p.most), step: 1, tint: Tint.teal) { m.plan(years: Int($0.rounded())) } }
                let paid = Double(p.paid * m.monthly), worth = p.worth * Double(m.monthly)
                Picture(figure: .bars(marks([("Put in", paid, bigMoney(paid, coin)), ("Worth now", worth, bigMoney(worth.rounded(), coin))], main: 1)))
                    .accessibilityElement().accessibilityLabel("Put in \(bigMoney(paid, coin)). Worth now \(bigMoney(worth.rounded(), coin)).")
                Text("Since \(day(p.since)), costs counted\(["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) ? " and dividends put back in" : ""). \(percent(p.low) == "0%" ? "It was never worth less than was put in." : "At its lowest, it was worth \(percent(p.low).dropFirst()) less than was put in.")").whole().textSelection(.enabled)
                quiet("You're looking at this one because you've heard of it. Most don't do as well as the famous ones.")
            }
            if let trouble = m.planTrouble { warning(trouble).font(.system(size: 12)) }
        }.onAppear { if m.plan == nil { m.planAgain() } }
    }
}
