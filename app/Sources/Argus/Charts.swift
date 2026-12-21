import ArgusCore
import SwiftUI

struct Line { let y: [Double]; let color: Color; let width: CGFloat; let dash: [CGFloat]; let opacity: Double }

/// Lines from day `a`, drawn up to day `t`. The scale covers the whole period, so replay doesn't jump about.
struct LineChart: View {
    let lines: [Line]; let a: Int, t: Int, last: Int, money: Bool
    var dates: [String]? = nil
    var hover: Int? = nil
    static let left: CGFloat = 52, right: CGFloat = 4

    var body: some View {
        Canvas { g, size in
            guard last > a else { return }
            let left = dates == nil ? 0 : Self.left, bottom: CGFloat = dates == nil ? 0 : 18
            let w = size.width - left - Self.right, h = size.height - bottom - 6
            let f: (Double) -> Double = money ? { log(max($0, 1e-6)) } : { $0 }
            var low = Double.infinity, high = -Double.infinity
            for l in lines { for v in l.y { low = min(low, f(v)); high = max(high, f(v)) } }
            if high - low < 1e-9 { low -= 0.01; high += 0.01 }
            let x = { (i: Int) in left + w * CGFloat(i) / CGFloat(last - a) }
            let y = { (v: Double) in 3 + h * CGFloat((high - f(v)) / (high - low)) }
            if let dates { axes(g, size, dates, low, high, left, x, y) }
            let step = max(1, (last - a) / Int(max(1, w * 1.5)))
            for l in lines where l.y.count > t - a {
                var p = Path()
                p.move(to: .init(x: x(0), y: y(l.y[0])))
                for i in stride(from: step, to: t - a, by: step) { p.addLine(to: .init(x: x(i), y: y(l.y[i]))) }
                p.addLine(to: .init(x: x(t - a), y: y(l.y[t - a])))
                g.stroke(p, with: .color(l.color.opacity(l.opacity)), style: .init(lineWidth: l.width, lineCap: l.dash.isEmpty ? .round : .butt, lineJoin: .round, dash: l.dash))
            }
            if let hover {
                g.stroke(Path { $0.move(to: .init(x: x(hover), y: 0)); $0.addLine(to: .init(x: x(hover), y: h + 6)) }, with: .color(Theme.overlay), lineWidth: 1)
            }
        }.accessibilityHidden(true)      // the same numbers are in the text beside it
    }

    private func axes(_ g: GraphicsContext, _ size: CGSize, _ dates: [String], _ low: Double, _ high: Double, _ left: CGFloat, _ x: (Int) -> CGFloat, _ y: (Double) -> CGFloat) {
        let step = [0.02, 0.05, 0.1, 0.2, 0.25].first { (high - low) / $0 <= 5 } ?? 0.25
        for v in money ? dollarTicks(exp(low), exp(high)) : Array(stride(from: 0.0, through: low - 1e-9, by: -step)) {
            g.stroke(Path { $0.move(to: .init(x: left, y: y(v))); $0.addLine(to: .init(x: size.width, y: y(v))) }, with: .color(Theme.surface), lineWidth: 1)
            g.draw(Text(money ? dollars(v) : percent(v)).font(.system(size: 11)).foregroundStyle(Theme.subtext), at: .init(x: left - 6, y: max(8, y(v))), anchor: .trailing)
        }
        var seen = "", end: CGFloat = -100
        for i in 0...(last - a) {
            let label = last - a < 500 ? month(dates[a + i]) : String(dates[a + i].prefix(4))
            if label != seen {
                if !seen.isEmpty, x(i) - end > 56, x(i) < size.width - 20 {
                    g.draw(Text(label).font(.system(size: 11)).foregroundStyle(Theme.subtext), at: .init(x: x(i), y: size.height - 7))
                    end = x(i)
                }
                seen = label
            }
        }
    }
}

/// The price over the last year: in the strategy's colour while it holds, paler when partly in, grey in cash.
struct TradeChart: View {
    let price: [Double], held: [Double], from: Int, to: Int, color: Color
    var body: some View {
        Canvas { g, size in
            guard to > from else { return }
            let p = price[from...to], low = p.min()!, high = p.max()!, h = size.height - 24
            let x = { (i: Int) in 6 + (size.width - 12) * CGFloat(i - from) / CGFloat(to - from) }
            let y = { (i: Int) in 12 + h * CGFloat((high - price[i]) / max(1e-9, high - low)) }
            for i in (from + 1)...to {
                let share = held[i - 1]
                g.stroke(Path { $0.move(to: .init(x: x(i - 1), y: y(i - 1))); $0.addLine(to: .init(x: x(i), y: y(i))) },
                         with: .color(share > 0 ? color.opacity(0.35 + 0.65 * share) : Theme.overlay), style: .init(lineWidth: share > 0 ? 2 : 1.2, lineCap: .round))
            }
            for i in (from + 1)...to where (held[i] > 0) != (held[i - 1] > 0) {
                let buy = held[i] > 0
                g.draw(Text(buy ? "▲" : "▼").font(.system(size: 9)).foregroundStyle(buy ? Theme.text : Theme.subtext), at: .init(x: x(i), y: y(i) + (buy ? 9 : -9)))
            }
        }.accessibilityLabel("Price over the year up to this day, with buys and sells")
    }
}
