import ArgusCore
import SwiftUI

/// Seven or eight tickers, best first by how the strategies did on them against just holding.
struct CompareRank: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let r: Compared, width: Double

    private var wide: Bool { width >= 620 }
    private let figure = 130.0

    var body: some View {
        let rank = r.rank!, by = rank.strategies.first { $0.id == c.rankedBy }
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Which did the strategies do best on?").serif(17, .semibold).whole().accessibilityAddTraits(.isHeader)
                Text(r.meaning(by: c.rankedBy)).fontWeight(.medium).whole().textSelection(.enabled)
                quiet(rank.luck(by: c.rankedBy)).textSelection(.enabled)
                explained("compare-rank", "Growth a year in its own currency, after trading costs, \(day(r.from)) to \(day(r.to)).", [
                    "\"Against holding\" is a strategy's growth a year less that of just holding the same ticker, in its own currency. Below 0, just holding did better. A point is 1% a year.",
                    "The typical strategy is the middle one of those tested, so a single lucky one can't carry a ticker.",
                    "\"Stood out\" means that, for the bumps taken, it did better than just holding, and than over 99% of random buy and sell dates. It can still have made less money than holding. It covers all the years that ticker was tested, not only these.",
                    "A ticker that grew little is easier to do better on, so the order is often just holding's growth upside down.",
                    "Trading costs are Argus's guess for each market, and your broker may charge more. Changing currency and tax on dividends aren't counted.",
                    "Past results, not advice.",
                ])
                ForEach(r.notes, id: \.self) { quiet($0) }
                // What makes one's strategies look better than they were.
                ForEach(r.tickers.filter { c.has($0.ticker) }.flatMap { t in placed(t.notes).strategies.map { brief($0, on: t.ticker) } }, id: \.self) { warning($0).font(.system(size: 12)) }
            }
            HStack(spacing: 8) {
                Text("Rank by").foregroundStyle(Theme.subtext).lineLimit(1).fixedSize().accessibilityHidden(true)
                Menu {
                    Picker("Rank by", selection: $c.rankedBy) {
                        Text("Typical strategy").tag(String?.none)
                        ForEach(rank.strategies) { Text($0.name).tag(String?.some($0.id)) }
                    }.pickerStyle(.inline).labelsHidden()
                } label: {
                    HStack(spacing: 6) { Text(by?.name ?? "Typical strategy"); Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)) }
                }.menuStyle(.button).menuIndicator(.hidden).buttonStyle(Pill()).fixedSize().accessibilityLabel("Rank by").accessibilityValue(by?.name ?? "Typical strategy")
            }
            if wide {
                HStack(alignment: .bottom, spacing: 12) {
                    Spacer(minLength: 0)
                    ForEach(["Against holding, a year", "Just holding, a year", "Stood out, all years"], id: \.self) { quiet($0).multilineTextAlignment(.trailing).frame(width: figure, alignment: .trailing) }
                }.accessibilityHidden(true)
            }
            ForEach(r.ranked(by: c.rankedBy).filter { c.has($0.ticker) }) { row in
                Divider().overlay(Theme.surface)
                Group { if wide { across(row) } else { down(row) } }
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("\(row.ticker), \(row.name). \(row.above) a year against just holding, which made \(row.hold) a year. Stood out, over all its years: \(row.stood)\(row.doubt.map { ". \($0)" } ?? "")")
            }
        }
        .padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14)
        .animation(Motion.open, value: c.rankedBy)
    }

    private func called(_ row: RankRow) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Named(ticker: row.ticker, color: c.color(row.ticker))
            Text(row.name).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(1)
            if let doubt = row.doubt { HStack(spacing: 4) { Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.yellow); Text(doubt) }.font(.system(size: 11)) }
        }
    }

    private func across(_ row: RankRow) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            called(row).frame(maxWidth: .infinity, alignment: .leading)
            Text(row.above).fontWeight(.semibold).frame(width: figure, alignment: .trailing)
            Text(row.hold).frame(width: figure, alignment: .trailing)
            Text(row.stood).frame(width: figure, alignment: .trailing)
        }.monospacedDigit().lineLimit(1)
    }

    private func down(_ row: RankRow) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            called(row)
            ForEach([("Against holding, a year", row.above), ("Just holding, a year", row.hold), ("Stood out, all years", row.stood)], id: \.0) { name, value in
                HStack { quiet(name); Spacer(minLength: 8); Text(value).fontWeight(name.hasPrefix("Against") ? .semibold : .regular).monospacedDigit() }
            }
        }
    }
}
