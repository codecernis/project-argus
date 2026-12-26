import ArgusCore
import SwiftUI

/// Which rules beat just holding on more than one of them, or the one that's chosen.
struct ComparePanel: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let r: Compared, width: Double

    private var shown: [Int] { r.tickers.indices.filter { c.has(r.tickers[$0].ticker) } }

    var body: some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            if let grid = r.grid {
                if let s = grid.strategies.first(where: { $0.id == c.strategy }) { one(s, grid) } else { every(grid) }
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private func period(_ grid: Compared.Grid) -> String { "\(day(grid.from)) to \(day(r.to))" }

    // MARK: Every strategy

    @ViewBuilder private func every(_ grid: Compared.Grid) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(grid.sentence).fontWeight(.semibold).whole().textSelection(.enabled)
            quiet(grid.luck)
            explained("compare-grid", "Growth after trading costs, \(period(grid)).", [
                "A strategy is a rule for when to hold something, and how much.",
                "Each figure is what it grew in that ticker's own currency, trading at the next day's open. Just holding is counted the same way, so it can differ a little from the chart.",
                "Trading costs are Argus's guess for each market, and your broker may charge more. Changing currency and tax on dividends aren't counted.",
                "The dot marks a figure above just holding that ticker. It can still be a loss, and it says nothing about how rough the ride was.",
                "Past results, not advice.",
            ])
            start(grid)
        }
        doubts
        // With four in a narrow panel, the names get lines of their own.
        let inner = width - 36, stacked = (inner - 108) / Double(max(1, shown.count)) < 58
        let cell = (stacked ? inner : inner - 108) / Double(max(1, shown.count))
        VStack(spacing: 2) {
            HStack(spacing: 0) {
                if !stacked { Color.clear.frame(width: 108, height: 1) }
                ForEach(shown, id: \.self) { i in Named(ticker: r.tickers[i].ticker, color: c.color(r.tickers[i].ticker), size: 11).frame(width: cell - 6, alignment: .trailing).padding(.leading, 6) }
            }.padding(.horizontal, 8).padding(.bottom, 4).accessibilityHidden(true)
            ForEach(grid.rows) { row in
                if row.id == "hold" {
                    line(row, stacked: stacked, cell: cell).background(Theme.base.opacity(0.7), in: .rect(cornerRadius: 10))
                        .accessibilityElement(children: .ignore).accessibilityLabel(spoken(row))
                } else {
                    Button { c.strategy = row.id } label: { line(row, stacked: stacked, cell: cell).contentShape(.rect) }
                        .buttonStyle(Row(marked: false)).accessibilityLabel(spoken(row)).accessibilityHint("Explains it")
                }
            }
        }.padding(10).card(14)
        HStack(spacing: 6) { dot; quiet("Did better than just holding it, even if both lost") }.accessibilityHidden(true)
    }

    /// The strategies can start later than the page does, so the same words get other figures.
    @ViewBuilder private func start(_ grid: Compared.Grid) -> some View { if let note = grid.note { quiet("\(note) So just holding differs from the page's growth.") } }

    /// What makes a ticker's strategies look better than they were.
    @ViewBuilder private var doubts: some View {
        let all = shown.flatMap { i in placed(r.tickers[i].notes).strategies.map { brief($0, on: r.tickers[i].ticker) } }
        if !all.isEmpty { VStack(alignment: .leading, spacing: 4) { ForEach(all, id: \.self) { warning($0).font(.system(size: 12)) } } }
    }

    private var dot: some View { Circle().fill(Theme.subtext).frame(width: 5, height: 5) }

    private func spoken(_ row: StrategyRow) -> String {
        ([row.name] + shown.map { "\(r.tickers[$0].ticker) \(row.texts[$0])\(row.beat[$0] ? ", did better than just holding" : "")" }).joined(separator: ", ")
    }

    private func line(_ row: StrategyRow, stacked: Bool, cell: Double) -> some View {
        let name = Text(row.name).font(.system(size: 12, weight: .medium)).multilineTextAlignment(.leading).whole()
        let figures = HStack(spacing: 0) {
            ForEach(shown, id: \.self) { i in
                HStack(spacing: 3) {
                    Spacer(minLength: 0)
                    if row.beat[i] { dot }
                    Text(row.texts[i]).font(.system(size: row.texts[i] == "Not tested" ? 11 : 12)).foregroundStyle(row.texts[i] == "Not tested" ? Theme.subtext : Theme.text)
                        .monospacedDigit().lineLimit(1).minimumScaleFactor(0.7)
                }.frame(width: cell)
            }
        }
        return Group {
            if stacked { VStack(alignment: .leading, spacing: 4) { name.frame(maxWidth: .infinity, alignment: .leading); figures } }
            else { HStack(spacing: 0) { name.frame(width: 108, alignment: .leading); figures } }
        }.padding(.horizontal, 8).padding(.vertical, 8)
    }

    // MARK: One of them

    @ViewBuilder private func one(_ s: Compared.Grid.Strategy, _ grid: Compared.Grid) -> some View {
        Button { c.strategy = nil } label: { Label("All strategies", systemImage: "chevron.left") }.buttonStyle(Pill())
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 9) {
                Image(systemName: symbol(strategy: s.id)).font(.system(size: 17, weight: .semibold)).accessibilityHidden(true)
                Text(s.name).serif(20, .semibold).whole().accessibilityAddTraits(.isHeader)
            }
            if let kind = kind(strategy: s.id) { Chip(Badge(kind.rawValue), Tint.of(kind)) }
            Text(s.description).whole().textSelection(.enabled)
        }
        VStack(alignment: .leading, spacing: 10) {
            Text("On these, against just holding").serif(15, .semibold).whole().accessibilityAddTraits(.isHeader)
            quiet("After trading costs, \(period(grid)).")
            start(grid)
            ForEach(shown, id: \.self) { i in
                let t = r.tickers[i].ticker, mine = s.growth[i].map(percent), held = grid.hold[i].map(percent)
                HStack(spacing: 8) {
                    Named(ticker: t, color: c.color(t)).frame(width: 88, alignment: .leading)
                    Text(mine ?? "Not tested").fontWeight(.semibold)
                    Spacer(minLength: 4)
                    Text(held.map { "holding \($0)" } ?? "").font(.system(size: 12)).foregroundStyle(Theme.subtext)
                }.monospacedDigit().lineLimit(1)
                .accessibilityElement(children: .ignore).accessibilityLabel("\(t): \(mine ?? "not tested"), against \(held ?? "no figure") for just holding")
            }
            quiet(grid.luck)
            doubts
        }.padding(Space.figures).frame(maxWidth: .infinity, alignment: .leading).card(14)
        if let guide = guides[s.id] {
            VStack(alignment: .leading, spacing: 10) {
                Text("How it works").serif(15, .semibold).accessibilityAddTraits(.isHeader)
                worded(guide.rule, in: "compare/\(s.id)")
                Chip(Badge("Works when"), Tint.teal)
                Text(guide.works).whole().textSelection(.enabled)
                Chip(Badge("Struggles when", .careful), Tint.teal)
                Text(guide.struggles).whole().textSelection(.enabled)
            }.padding(Space.figures).frame(maxWidth: .infinity, alignment: .leading).card(14)
        }
    }
}
