import ArgusCore
import SwiftUI

/// What the chosen one does, how it did here, when it works, and who else has tested the idea. All start open.
/// The longest is second, so the two columns end up about as long.
struct StrategyCards: Explains {
    @ObservedObject var m: Model
    let r: TickerResult, s: Strategy

    var body: some View {
        let guide = guides[s.id]        // none for one you wrote yourself
        Columns {
            card("does", "What does it do?", s.name, symbol(strategy: s.id), tint: color(s, in: r)) {
                text(s.description)
                if let guide { worded(guide.rule, in: "\(s.id)/does") }
                if let setting = settingText(s.id, s.windows.map(\.setting)) { text(setting) }
            }
            card("here", "How did it do here?", "\(r.from.prefix(4)) to \(r.through.prefix(4))", "chart.xyaxis.line") {
                VStack(alignment: .leading, spacing: 4) {
                    LineChart(lines: [Line(name: "Just holding", color: Theme.subtext, values: r.hold.balance, width: 1, dash: Theme.holdDash), Line(name: s.name, color: color(s, in: r), values: s.balance, width: 1.5)],
                              dates: r.dates, fit: [r.hold.balance] + r.strategies.map(\.balance), bare: true).frame(height: 90).accessibilityHidden(true)
                    worded("The whole [test](argus:test). The dashed line is just holding.", in: "\(s.id)/here").font(.system(size: 12)).foregroundStyle(Theme.subtext)
                }
                text(against(s, r.hold))
                worded("Its [worst drop](argus:drop) was \(percent(s.measures.drop)), against \(percent(r.hold.measures.drop)) for just holding.", in: "\(s.id)/here")
                fact("Last step, \(day(s.now.decided))", s.now.reason)
            }
            if let guide {
                card("when", "When does it work?", "And when it struggles", "cloud.sun") {
                    fact("Works when", guide.works)
                    fact("Struggles when", guide.struggles)
                }
            }
            card("luck", "Could it be luck?", "Against random dates", "dice") { text(luckText(s.luck)) }
            if let guide {
                card("from", "Where does it come from?", s.id == "buy_the_dip" ? "One test, and a guide to RSI" : "Others tested rules like this", "books.vertical") {
                    ForEach(guide.sources, id: \.url) { source in
                        VStack(alignment: .leading, spacing: 2) {
                            outward(source.title, source.url)
                            quiet(source.by)
                            text(source.says).padding(.top, 2)
                        }
                    }
                    quiet(s.id == "buy_the_dip" ? "This is one analyst's test. No academic study turned up." : "Neither tested Argus's exact rule.")
                }
            }
        }.transition(Motion.arrive(from: -6))
    }

    private func card(_ id: String, _ title: String, _ short: String, _ symbol: String, tint: Color = Theme.text, @ViewBuilder content: () -> some View) -> some View {
        let key = "\(s.id)/\(id)", on = m.open[key] ?? true
        return Fold(title, short, symbol: symbol, tint: tint, on: on, toggle: { m.open[key] = !on }, content: content)
    }

    private func text(_ all: String) -> some View { Text(all).whole().textSelection(.enabled) }

    private func fact(_ title: String, _ all: String) -> some View {
        VStack(alignment: .leading, spacing: 1) { quiet(title); text(all) }
    }
}

/// When none is chosen: what they came to, and what one is.
struct StrategyIntro: Explains {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(truth(r)).fontWeight(.semibold).whole()
            if !r.strategies.isEmpty { Text("A strategy is a rule for when to hold it, and how much. Choose one under the chart to see how it works, or press \(Image(systemName: "sidebar.left")) above the chart to compare them.").whole()
                .accessibilityLabel("A strategy is a rule for when to hold it, and how much. Choose one under the chart to see how it works, or open the strategy list to compare them.") }
        }.textSelection(.enabled).padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14)
    }
}

/// What went wrong with the strategies, always on the page.
struct Cautions: Explains {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        let all = placed(r.notes).strategies + r.failed.sorted { $0.key < $1.key }.map { failedLine($0.key, $0.value) }
        if !all.isEmpty {
            VStack(alignment: .leading, spacing: 4) { ForEach(all, id: \.self) { warning($0).font(.system(size: 12)) } }
        }
    }
}
