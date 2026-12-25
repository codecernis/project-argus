import ArgusCore
import SwiftUI

/// A strategy keeps its colour wherever it's ranked.
func color(_ s: Strategy, in r: TickerResult) -> Color { Theme.lines[(r.strategies.firstIndex { $0.id == s.id } ?? 0) % Theme.lines.count] }

/// One ticker: its price on the left, and what it all means on the right.
struct Detail: View {
    @ObservedObject var m: Model
    let r: TickerResult

    private var range: Stretch { r.ranges[m.range] }
    private var picked: Strategy? { r.strategies.first { $0.id == m.selected } }
    /// Only beside their list, which says which line is which.
    private var strategies: Bool { m.tab == .strategies && !m.hidden }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            GeometryReader { space in
                HStack(alignment: .top, spacing: 12) {
                    VStack(alignment: .leading, spacing: 8) {
                        chart
                        Text("Past prices, not advice.\(["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) ? " Adjusted for splits and dividends." : "") Equal height is equal % gain.")
                            .font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
                    }.frame(maxWidth: .infinity, maxHeight: .infinity)
                    Sidebar(m: m, r: r, widens: sidebarWidth(content: space.size.width, wide: true) > 400).frame(width: sidebarWidth(content: space.size.width, wide: m.wide)).frame(maxHeight: .infinity)
                }
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 12) {
                Button { m.back() } label: { Image(systemName: "chevron.left").font(.system(size: 13, weight: .semibold)).frame(width: 30, height: 30).background(Theme.surface, in: .circle).contentShape(.circle) }
                    .buttonStyle(PressStyle()).help("Back to search").accessibilityLabel("Back to search")
                    .background(Button("") { m.escape() }.keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true))
                Image(systemName: symbol(kind: r.kind)).font(.system(size: 17)).foregroundStyle(Theme.subtext).accessibilityHidden(true)
                Text(r.ticker).serif(28).lineLimit(1).fixedSize()
                Text(r.name).font(.system(size: 14)).foregroundStyle(Theme.subtext).lineLimit(1).help(r.name)
                Text(priceText(r.lately.close, r)).font(.system(size: 20, weight: .semibold)).monospacedDigit().fixedSize()
                    .help("The last close, \(day(r.through))").accessibilityLabel("Last close \(priceText(r.lately.close, r))")
                Spacer(minLength: 8)
                if earlierDay(r.ran, now: .now) {
                    Button { m.test(Found(ticker: r.ticker, name: r.name)) } label: { Label("Test again", systemImage: "arrow.clockwise") }.buttonStyle(Pill()).accessibilityLabel("Test \(r.ticker) again with the newest prices")
                }
            }
            ForEach(placed(r.notes).top, id: \.self) { warning($0).font(.system(size: 12)) }
        }
    }

    private var controls: some View {
        HStack(spacing: 10) {
            Choices(all: Array(r.ranges.enumerated()).map { ($0.offset, $0.element.id) }, now: m.range, label: { ["YTD": "This year so far", "1Y": "One year", "5Y": "Five years"][$0] ?? "Its whole history" }) { m.range = $0 }
            Spacer(minLength: 0)
            if picked != nil, strategies { Button { m.selected = nil } label: { Label("Show all", systemImage: "chart.xyaxis.line") }.buttonStyle(Pill()).help("Show all strategies").accessibilityLabel("Show all strategies") }
            if m.tab == .strategies {
                let name = m.hidden ? "Show strategies" : "Hide strategies"
                Button { m.hidden.toggle() } label: { Label(name, systemImage: m.hidden ? "eye" : "eye.slash") }.buttonStyle(Pill()).help(name).accessibilityLabel(name)
            }
        }
    }

    private var chart: some View {
        let from = range.from, close = r.price.close, worth = { (s: Strategy) in line(s.balance, over: close, from: from) }
        let shown = !strategies ? [] : picked.map { [$0] } ?? r.strategies, price = Array(close[from...])
        return VStack(alignment: .leading, spacing: 8) {
            // In a narrow window the buttons keep only their symbols, or they'd push the sidebar off the edge.
            ViewThatFits(in: .horizontal) { controls; controls.labelStyle(.iconOnly) }
            Text(changeText(range, since: r.price.dates[from], kind: r.kind)).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole()
            ZStack {
            LineChart(lines: [Line(name: r.ticker, color: Theme.text, values: price, width: 1.75, filled: shown.isEmpty)] + shown.map { Line(name: $0.name, color: color($0, in: r), values: worth($0)) },
                      dates: Array(r.price.dates[from...]), fit: [price] + (!strategies ? [] : r.strategies.map(worth)), say: { priceText($0, r) })
                .accessibilityElement().accessibilityLabel("Price chart, \(changeText(range, since: r.price.dates[from], kind: r.kind)). Ends at \(priceText(close.last!, r)). "
                    + shown.map { "\($0.name) ends at \(priceText(worth($0).last ?? 0, r))." }.joined(separator: " "))
                // A new range fades in. Its lines have other days on another scale, so there's nothing true to slide between.
                .id(m.range).transition(.opacity)
            }.animation(Motion.fade, value: m.range)
        }.padding(14).frame(maxHeight: .infinity).card()
    }
}
