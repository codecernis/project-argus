import ArgusCore
import SwiftUI

/// A strategy keeps its colour wherever it's ranked.
func color(_ s: Strategy, in r: TickerResult) -> Color { Theme.lines[(r.strategies.firstIndex { $0.id == s.id } ?? 0) % Theme.lines.count] }

/// One ticker. Its name, price and tabs stay put, and the page scrolls under them.
struct Detail: View {
    @ObservedObject var m: Model
    let r: TickerResult, window: CGSize

    private var range: Stretch { r.ranges[m.range] }
    private var picked: Strategy? { r.strategies.first { $0.id == m.selected } }
    /// Only on their own tab, whose list says which line is which.
    private var strategies: Bool { m.tab == .strategies && !m.hidden }
    private let fade = 12.0
    private var content: Double { min(Space.widest, window.width - Space.edge * 2) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            ZStack(alignment: .topLeading) {
                Group {
                    if m.full {
                        VStack(alignment: .leading, spacing: 8) { chart.zIndex(1); under }.padding(.top, fade)
                    } else {
                        ScrollView {
                            page.frame(width: content).frame(maxWidth: .infinity).padding(.top, fade).padding(.bottom, Space.edge)
                        }
                        // What scrolls away fades out under the header.
                        .mask { VStack(spacing: 0) { LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom).frame(height: fade); Rectangle() } }
                        // Out to the window's edges, so the scroll bar isn't on top of a card.
                        .padding(.horizontal, -Space.edge).padding(.bottom, -Space.cards)
                        .id(m.tab)      // each tab starts at its top
                    }
                }.disabled(m.listing).accessibilityHidden(m.listing)
                if m.listing { list }
            }.animation(Motion.glide, value: m.listing)
        }
    }

    /// Every strategy, over the page. Clicking beside it closes it.
    @ViewBuilder private var list: some View {
        Theme.base.opacity(0.6).contentShape(.rect).onTapGesture { m.listing = false }
            .padding(.horizontal, -Space.edge).padding(.bottom, -Space.cards).accessibilityHidden(true).transition(.opacity)
        ViewThatFits(in: .vertical) {
            StrategyList(m: m, r: r)
            ScrollView { StrategyList(m: m, r: r) }
        }
        .card(14).clipShape(.rect(cornerRadius: 14)).shadow(color: .black.opacity(0.45), radius: 24, y: 8)
        // Its corner is on the chart's.
        .frame(width: listWidth(window: window.width)).padding(.top, fade).padding(.leading, m.full ? 0 : max(0, (window.width - Space.edge * 2 - content) / 2))
        .transition(Motion.reduced ? .opacity : .offset(x: -60).combined(with: .opacity))
    }

    /// The chart is the same on both tabs. Only what's under it changes.
    private var page: some View {
        VStack(alignment: .leading, spacing: Space.cards) {
            VStack(alignment: .leading, spacing: 8) { chart.frame(height: chartHeight(window: window.height)).zIndex(1); under }.zIndex(1)     // its label can hang below it
            switch m.tab {
            case .stock: Questions(m: m, r: r)
            case .strategies:
                Cautions(m: m, r: r)
                if let picked { StrategyCards(m: m, r: r, s: picked) } else { StrategyIntro(m: m, r: r) }
            }
        }
    }

    /// The lines' names, where there are any, and the small print.
    @ViewBuilder private var under: some View {
        if m.tab == .strategies, !r.strategies.isEmpty { Key(m: m, r: r).padding(.vertical, 4) }
        caption
        if m.tab == .strategies, m.full { Cautions(m: m, r: r) }
    }

    private var caption: some View {
        Text("Past prices, not advice.\(["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) ? " Adjusted for splits and dividends." : "") Equal height is equal % gain.")
            .font(.system(size: 12)).foregroundStyle(Theme.subtext).whole()
    }

    private var header: some View {
        let age = age(through: r.through, today: today)
        return VStack(alignment: .leading, spacing: 12) {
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
            HStack(spacing: 12) {
                Choices(all: Tab.allCases.map { ($0, $0 == .stock && r.kind != "EQUITY" ? "Overview" : $0.rawValue) }, now: m.tab, symbol: { $0 == .stock ? symbol(kind: r.kind) : "list.bullet" }) { m.tab = $0 }
                Spacer(minLength: 0)
                if !age.old { quiet(age.text) }
            }
            let notes = (age.old ? [age.text] : []) + placed(r.notes).top
            if !notes.isEmpty { VStack(alignment: .leading, spacing: 4) { ForEach(notes, id: \.self) { warning($0).font(.system(size: 12)) } } }
        }.frame(maxWidth: m.full ? .infinity : content).frame(maxWidth: .infinity)
    }

    /// With the change over the range beside the dates, or on its own line where there's no room. The way to the list keeps its name the longest.
    private func controls(_ change: Text?, named: Bool = false) -> some View {
        HStack(spacing: 6) {
            wayToList(named: named)
            dates
            change?.lineLimit(1).fixedSize().padding(.leading, 4)
            Spacer(minLength: 0)
            views
        }
    }

    @ViewBuilder private func wayToList(named: Bool) -> some View {
        if m.tab == .strategies {
            Button { m.listing = true } label: {
                let label = Label("Strategies", systemImage: "sidebar.left")
                if named { label.labelStyle(.titleAndIcon) } else { label }
            }.buttonStyle(Pill()).help("Compare every strategy").accessibilityLabel("Open the strategy list")
        }
    }

    private var dates: some View {
        Choices(all: Array(r.ranges.enumerated()).map { ($0.offset, $0.element.id) }, now: m.range, label: { ["YTD": "This year so far", "1Y": "One year", "5Y": "Five years"][$0] ?? "Its whole history" }) { m.range = $0 }
    }

    /// What's drawn, and how big.
    @ViewBuilder private var views: some View {
        if picked != nil, strategies { Button { m.selected = nil } label: { Label("Show all", systemImage: "chart.xyaxis.line") }.buttonStyle(Pill()).help("Show all strategies").accessibilityLabel("Show all strategies") }
        if m.tab == .strategies, !r.strategies.isEmpty {
            let name = m.hidden ? "Show strategies" : "Hide strategies"
            Button { m.hidden.toggle() } label: { Label(name, systemImage: m.hidden ? "eye" : "eye.slash") }.buttonStyle(Pill()).help(name).accessibilityLabel(name)
        }
        let name = m.full ? "Smaller chart" : "Full chart"
        Button { m.full.toggle() } label: { Label(name, systemImage: m.full ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right") }.buttonStyle(Pill()).help(name).accessibilityLabel(name)
    }

    private var chart: some View {
        let from = range.from, close = r.price.close, worth = { (s: Strategy) in line(s.balance, over: close, from: from) }
        let shown = !strategies ? [] : picked.map { [$0] } ?? r.strategies, price = Array(close[from...])
        return VStack(alignment: .leading, spacing: 8) {
            let change = Text(changeText(range, since: r.price.dates[from], kind: r.kind)).font(.system(size: 12)).foregroundStyle(Theme.subtext)
            // Where it's tight the buttons keep only their symbols before the change moves to its own line, so the chart is as tall on both tabs.
            ViewThatFits(in: .horizontal) {
                controls(change)
                controls(change, named: true).labelStyle(.iconOnly)
                controls(change).labelStyle(.iconOnly)
                VStack(alignment: .leading, spacing: 8) { controls(nil); change.whole() }
                VStack(alignment: .leading, spacing: 8) { controls(nil, named: true).labelStyle(.iconOnly); change.whole() }
                VStack(alignment: .leading, spacing: 8) { controls(nil).labelStyle(.iconOnly); change.whole() }
                // macOS can squeeze the window to about 420 points.
                VStack(alignment: .leading, spacing: 8) { HStack(spacing: 6) { wayToList(named: true); Spacer(minLength: 0); views }.labelStyle(.iconOnly); dates; change.whole() }
            }
            ZStack {
            LineChart(lines: [Line(name: r.ticker, color: Theme.text, values: price, width: 1.75, filled: shown.isEmpty)] + shown.map { Line(name: $0.name, color: color($0, in: r), values: worth($0)) },
                      dates: Array(r.price.dates[from...]), fit: [price] + (!strategies ? [] : r.strategies.map(worth)), say: { priceText($0, r) }, pointed: m.pointed)
                .accessibilityElement().accessibilityLabel("Price chart, \(changeText(range, since: r.price.dates[from], kind: r.kind)). Ends at \(priceText(close.last!, r)). "
                    + shown.map { "\($0.name) ends at \(priceText(worth($0).last ?? 0, r))." }.joined(separator: " "))
                // A new range fades in. Its lines have other days on another scale, so there's nothing true to slide between.
                .id(m.range).transition(.opacity)
            }.animation(Motion.fade, value: m.range)
        }.padding(Space.inside).frame(maxHeight: .infinity).card(14)
    }
}
