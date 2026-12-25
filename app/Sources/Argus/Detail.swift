import ArgusCore
import SwiftUI

extension Verdict {
    var icon: String { switch self { case .beats: "checkmark.circle.fill"; case .maybe: "questionmark.circle"; case .no: "minus.circle" } }
}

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
                        Text("Past prices, not advice. \(["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) ? "Old prices are adjusted for splits and dividends. " : "")The same height up the chart is always the same % gain.")
                            .font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
                    }.frame(maxWidth: .infinity, maxHeight: .infinity)
                    Sidebar(m: m, r: r, widens: sidebarWidth(content: space.size.width, wide: true) > 400).frame(width: sidebarWidth(content: space.size.width, wide: m.wide)).frame(maxHeight: .infinity)
                }
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Button { m.back() } label: { Label("Search", systemImage: "chevron.left") }.accessibilityLabel("Back to search")
                    .background(Button("") { m.escape() }.keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true))
                Text(r.ticker).font(.system(size: 22, weight: .bold))
                Text(r.name).font(.system(size: 15)).lineLimit(1).help(r.name)
                Text(priceText(r.lately.close, r)).font(.system(size: 17, weight: .semibold)).monospacedDigit().fixedSize()
                    .help("The last close, \(day(r.through))").accessibilityLabel("Last close \(priceText(r.lately.close, r))")
                Spacer(minLength: 8)
                if earlierDay(r.ran, now: .now) {
                    Button("Test again") { m.test(Found(ticker: r.ticker, name: r.name)) }.accessibilityLabel("Test \(r.ticker) again with the newest prices")
                }
            }
            ForEach(placed(r.notes).top, id: \.self) { warning($0).font(.system(size: 12)) }
        }
    }

    private var chart: some View {
        let from = range.from, close = r.price.close, worth = { (s: Strategy) in line(s.balance, over: close, from: from) }
        let shown = !strategies ? [] : picked.map { [$0] } ?? r.strategies, price = Array(close[from...])
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Choices(all: Array(r.ranges.enumerated()).map { ($0.offset, $0.element.id) }, now: m.range, label: { ["YTD": "This year so far", "1Y": "One year", "5Y": "Five years"][$0] ?? "Its whole history" }) { m.range = $0 }
                Spacer(minLength: 0)
                if picked != nil, strategies { Button("Show all") { m.selected = nil }.accessibilityLabel("Show all strategies") }
                if m.tab == .strategies { Button(m.hidden ? "Show strategies" : "Hide strategies") { m.hidden.toggle() } }
            }.controlSize(.small)
            Text(changeText(range, since: r.price.dates[from], kind: r.kind)).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole()
            LineChart(lines: [Line(name: r.ticker, color: Theme.text, values: price, width: 2)] + shown.map { Line(name: $0.name, color: color($0, in: r), values: worth($0)) },
                      dates: Array(r.price.dates[from...]), fit: [price] + (!strategies ? [] : r.strategies.map(worth)), say: { priceText($0, r) })
                .accessibilityElement().accessibilityLabel("Price chart, \(changeText(range, since: r.price.dates[from], kind: r.kind)). Ends at \(priceText(close.last!, r)). "
                    + shown.map { "\($0.name) ends at \(priceText(worth($0).last ?? 0, r))." }.joined(separator: " "))
        }.padding(12).frame(maxHeight: .infinity).card()
    }
}

/// A row of buttons where one is chosen.
struct Choices<Value: Equatable>: View {
    let all: [(Value, String)], now: Value
    var label: (String) -> String = { $0 }
    let pick: (Value) -> Void

    var body: some View {
        HStack(spacing: 2) {
            ForEach(all, id: \.1) { value, name in
                let on = value == now
                Button { pick(value) } label: {
                    Text(name).fontWeight(on ? .semibold : .regular).foregroundStyle(on ? Theme.text : Theme.subtext).lineLimit(1).fixedSize()
                        .padding(.horizontal, 9).padding(.vertical, 5).background(on ? Theme.surface : .clear, in: .rect(cornerRadius: 7)).contentShape(.rect)
                }.buttonStyle(.plain).accessibilityLabel(label(name)).accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }
}
