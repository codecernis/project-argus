import ArgusCore
import SwiftUI

/// Every strategy, ranked against just holding.
struct StrategyList: Explains {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .top, spacing: 8) {
                    Text(truth(r)).fontWeight(.semibold).whole()
                    Spacer(minLength: 0)
                    Button { m.listing = false } label: { Image(systemName: "xmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext).frame(width: 24, height: 20).contentShape(.rect) }
                        .buttonStyle(PressStyle()).help("Close the list").accessibilityLabel("Close the list")
                }
                explained("rank", "Ordered by return for the bumps taken, not by money made. Covers the whole test, \(r.from.prefix(4)) to \(r.through.prefix(4)), not the chart's dates.",
                          ["A strategy is a rule for when to hold it, and how much.", "The dashed mark on each bar is where just holding came to. It's the one to beat.", "Where something lost money, the thin line is zero and a hollow bar is a loss. For worst drop, shorter is gentler."])
            }
            ForEach(placed(r.notes).strategies, id: \.self) { warning($0).font(.system(size: 12)) }
            VStack(spacing: 2) {
                HStack(spacing: 10) {
                    Path { $0.move(to: .init(x: 1, y: 0)); $0.addLine(to: .init(x: 1, y: 12)) }.stroke(Theme.text, style: Theme.mark).frame(width: 2, height: 12)
                    Text("Just holding").padding(.leading, -4)
                    Spacer(minLength: 0); Text("Made a year").frame(width: cell, alignment: .leading); Text("Worst drop").frame(width: cell, alignment: .leading) }
                    .font(.system(size: 12)).foregroundStyle(Theme.subtext).padding(.horizontal, 10).accessibilityHidden(true)
                line("Just holding", "arrow.right", Theme.subtext, r.hold.measures, bold: true)
                    .background(Theme.base.opacity(0.7), in: .rect(cornerRadius: 10)).padding(.bottom, 4)
                    .accessibilityElement().accessibilityLabel("Just holding, the one to beat, \(percent(r.hold.measures.annual)) a year, \(percent(r.hold.measures.drop)) at worst")
                ForEach(Array(ranked(r.strategies).enumerated()), id: \.element.id) { i, s in row(i + 1, s) }
            }
            ForEach(r.failed.sorted { $0.key < $1.key }, id: \.key) { id, why in warning(failedLine(id, why)).font(.system(size: 12)) }
        }.padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading)
    }

    private let cell: CGFloat = 84

    private func row(_ rank: Int, _ s: Strategy) -> some View {
        let on = s.id == m.selected
        return Button { m.pick(s.id) } label: { line(s.name, symbol(strategy: s.id), color(s, in: r), s.measures, bold: on).contentShape(.rect) }
            .buttonStyle(Row(marked: on)).accessibilityLabel("Number \(rank), \(s.name), \(percent(s.measures.annual)) a year, \(percent(s.measures.drop)) at worst").accessibilityAddTraits(on ? .isSelected : [])
    }

    private func line(_ name: String, _ symbol: String, _ color: Color, _ x: Measures, bold: Bool) -> some View {
        let all = r.strategies.map(\.measures.annual) + [r.hold.measures.annual], top = max(0, all.max() ?? 0), low = min(0, all.min() ?? 0)
        return HStack(spacing: 10) {
            Image(systemName: symbol).font(.system(size: 13, weight: .semibold)).foregroundStyle(color).frame(width: 20)
            Text(name).fontWeight(bold ? .semibold : .regular).lineLimit(3).whole().multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
            Gauge(text: percent(x.annual), value: x.annual, holding: r.hold.measures.annual, low: low, high: top, color: Theme.text).frame(width: cell)
            Gauge(text: percent(x.drop), value: -x.drop, holding: -r.hold.measures.drop, low: 0, high: 1, color: Theme.grey).frame(width: cell)
        }.padding(.horizontal, 10).padding(.vertical, 10)
    }
}

/// A number over a bar from zero, with a dashed mark where just holding came to.
private struct Gauge: View {
    let text: String, value, holding, low, high: Double, color: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(text).font(.system(size: 13, weight: .medium)).monospacedDigit().foregroundStyle(Theme.text)
            Canvas { g, size in
                let width = max(high - low, 0.0001), x = { (v: Double) in size.width * CGFloat((min(max(v, low), high) - low) / width) }
                g.fill(Path(roundedRect: .init(x: 0, y: 3, width: size.width, height: 6), cornerRadius: 3), with: .color(Theme.surface))
                let from = min(x(0), x(value)), to = max(x(0), x(value))
                let bar = CGRect(x: from, y: 3, width: max(1, to - from), height: 6)
                if value > 0 { g.fill(Path(roundedRect: bar, cornerRadius: min(3, bar.width / 2)), with: .color(color)) }
                if value < 0 { g.stroke(Path(roundedRect: bar.insetBy(dx: min(0.75, bar.width / 2), dy: 0.75), cornerRadius: min(2.25, bar.width / 2)), with: .color(color), lineWidth: 1.5) }
                // Where there are losses, zero isn't at the edge.
                if low < 0 { g.fill(Path(CGRect(x: min(size.width - 1, x(0)), y: 0, width: 1, height: 12)), with: .color(Theme.subtext)) }
                let at = min(size.width - 1, max(1, x(holding)))
                let mark = Path { $0.move(to: .init(x: at, y: 0)); $0.addLine(to: .init(x: at, y: 12)) }
                // Edged in the panel's colour, or it would vanish against a bar.
                if value != holding { g.stroke(mark, with: .color(Theme.mantle), lineWidth: 4); g.stroke(mark, with: .color(Theme.text), style: Theme.mark) }
            }.frame(height: 12)
        }
    }
}
