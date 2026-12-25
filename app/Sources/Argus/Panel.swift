import ArgusCore
import SwiftUI

/// A symbol that hops once when it appears.
private struct Bounce: ViewModifier {
    @StateObject private var hop = Box(0)
    func body(content: Content) -> some View {
        content.symbolEffect(.bounce, value: hop.value).onAppear { if !Motion.reduced { hop.value = 1 } }
    }
}

/// The strategies, beside the page: the best and worst this year, a search, and the list. Or the one that's chosen.
struct Panel: Explains {
    @ObservedObject var m: Model
    let r: TickerResult
    @FocusState private var typing: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            if let picked = m.picked { one(picked) } else { every }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: Every strategy

    @ViewBuilder private var every: some View {
        let all = r.thisYear, held = r.heldYear, filter = m.filter, bright = m.bright, found = all.filter { filter.finds($0, held: held) }
        VStack(alignment: .leading, spacing: 4) {
            Text(yearTruth(all, held: held, year: r.year)).fontWeight(.semibold).whole().textSelection(.enabled)
            if !all.isEmpty {
                explained("rank", "Ordered by profit this year, to \(day(r.through)).",
                          ["A strategy is a rule for when to hold it, and how much.", "Green is the best of these, not better than just holding.", "Strategies trade at the next day's open, so just holding is counted that way here too. It can be a few points off the chart, which goes by closing prices.", "One year is short, and early in January it's only days. Choose a strategy to see its whole test."])
            }
        }
        // Someone in for years sees the plan before the ranking.
        if m.plans, m.horizon == .longer { MonthlyPlan(m: m, r: r) }
        let four = bestAndWorst(all)
        if !four.isEmpty {
            Grid(horizontalSpacing: 10, verticalSpacing: 10) {
                GridRow { ForEach(four.prefix(2), id: \.title) { card($0.title, $0.good, $0.placed) } }
                GridRow { ForEach(four.suffix(2), id: \.title) { card($0.title, $0.good, $0.placed) } }
            }
        }
        if !all.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                bar
                if let said = filter.hint ?? filter.said.map({ "\(found.isEmpty ? "None" : "\(found.count) of \(all.count)"): \($0)" }) { quiet(said).padding(.horizontal, 4) }
            }
            VStack(spacing: 2) {
                HStack(spacing: 10) { Spacer(minLength: 0); Text(r.year).frame(width: gained, alignment: .trailing); Text("Worst drop").frame(width: fell, alignment: .trailing) }
                    .font(.system(size: 12)).foregroundStyle(Theme.subtext).padding(.horizontal, 10).padding(.bottom, 2).accessibilityHidden(true)
                line("Just holding", "arrow.right", Theme.subtext, held, nil).background(Theme.base.opacity(0.7), in: .rect(cornerRadius: 10))
                    .accessibilityElement().accessibilityLabel("Just holding, \(percent(held.gain)) this year, \(percent(held.drop)) at worst")
                ForEach(found) { p in
                    Button { m.selected = p.id } label: { line(p.strategy.name, symbol(strategy: p.id), bright.contains(p.id) ? color(p.strategy) : Theme.grey, p.year, p.strategy).contentShape(.rect) }
                        .buttonStyle(Row(marked: false)).accessibilityLabel("\(p.strategy.name), \(percent(p.year.gain)) this year, \(percent(p.year.drop)) at worst")
                }
            }.padding(10).card(14)
        }
        if m.plans, m.horizon != .longer { MonthlyPlan(m: m, r: r) }
        Cautions(m: m, r: r)
    }

    private let gained: CGFloat = 54, fell: CGFloat = 66

    private func line(_ name: String, _ symbol: String, _ color: Color, _ y: Year, _ s: Strategy?) -> some View {
        HStack(spacing: 10) {
            Image(systemName: symbol).font(.system(size: 13, weight: .semibold)).foregroundStyle(color).frame(width: 20)
            VStack(alignment: .leading, spacing: 1) {
                Text(name).lineLimit(3).whole().multilineTextAlignment(.leading)
                if let s, let kind = kind(strategy: s.id) {
                    Text("\(Text(kind.rawValue).foregroundStyle(Tint.of(kind)).fontWeight(.semibold)) \(Text("· \(holdingText(s.now.position).lowercased())").foregroundStyle(Theme.subtext))").font(.system(size: 11))
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
            Text(percent(y.gain)).fontWeight(.semibold).frame(width: gained, alignment: .trailing)
            Text(percent(y.drop)).foregroundStyle(Theme.subtext).frame(width: fell, alignment: .trailing)
        }.monospacedDigit().padding(.horizontal, 10).padding(.vertical, 9)
    }

    private func card(_ title: String, _ good: Bool, _ p: Placed) -> some View {
        let tint = good ? Theme.good : Theme.bad
        return Button { m.selected = p.id } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 12)).foregroundStyle(Theme.subtext)
                Text(percent(p.year.gain)).font(.system(size: 20, weight: .semibold)).monospacedDigit().foregroundStyle(tint)
                Text(p.strategy.name).font(.system(size: 12, weight: .medium)).lineLimit(1).minimumScaleFactor(0.85)
            }
            .padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(tint.opacity(0.08), in: .rect(cornerRadius: 12)).overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(tint.opacity(0.55))).contentShape(.rect)
        }.buttonStyle(PressStyle()).accessibilityLabel("\(title): \(p.strategy.name), \(percent(p.year.gain)) this year")
    }

    private var bar: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.subtext).accessibilityHidden(true)
            TextField("", text: $m.find).textFieldStyle(.plain).focused($typing)
                .background(alignment: .leading) { if m.find.isEmpty { Text("Breakout, >20% or drop<30").foregroundStyle(Theme.subtext).lineLimit(1).fixedSize().accessibilityHidden(true) } }
                .accessibilityLabel("Find a strategy by name or by numbers")
            if !m.find.isEmpty {
                Button { m.find = ""; typing = true } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.subtext).contentShape(.rect) }.buttonStyle(PressStyle()).help("Clear").accessibilityLabel("Clear the search")
            }
        }
        .padding(.horizontal, 12).frame(height: 38).background(Theme.mantle, in: .rect(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(typing ? Theme.accent : Theme.surface, lineWidth: 1.5)).animation(Motion.fade, value: typing)
    }

    // MARK: One of them

    @ViewBuilder private func one(_ p: Placed) -> some View {
        Button { m.selected = nil } label: { Label("All strategies", systemImage: "chevron.left") }.buttonStyle(Pill())
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 9) {
                Image(systemName: symbol(strategy: p.id)).font(.system(size: 17, weight: .semibold)).foregroundStyle(color(p.strategy)).modifier(Bounce()).accessibilityHidden(true)
                Text(p.strategy.name).serif(20, .semibold).accessibilityAddTraits(.isHeader)
            }
            Chips {
                if let kind = kind(strategy: p.id) { Chip(Badge(kind.rawValue), Tint.of(kind)) }
                ForEach(pills(p.strategy), id: \.text) { Chip($0, Tint.blue) }
            }.padding(.vertical, 4)
            Text("\(percent(p.year.gain)) so far in \(r.year), against \(percent(r.heldYear.gain)) for just holding.").whole().textSelection(.enabled)
        }
        StrategyCards(m: m, r: r, s: p.strategy)
    }
}
