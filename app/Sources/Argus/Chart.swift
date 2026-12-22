import ArgusCore
import SwiftUI

/// 10,000 put into the strategy against 10,000 just held, on a log scale.
struct GrowthChart: View {
    let strategy, hold: [Double]
    let dates: [String]

    var body: some View {
        Canvas { g, size in
            let n = dates.count, left: CGFloat = 46, bottom: CGFloat = 20
            let w = size.width - left - 6, h = size.height - bottom - 8
            guard n > 1, w > 0, h > 0 else { return }
            let all = (strategy + hold).map { max($0, 1e-12) * 10_000 }
            var low = all.min()!, high = all.max()!
            if high / low < 1.02 { low *= 0.99; high *= 1.01 }
            let x = { (i: Int) in left + w * CGFloat(i) / CGFloat(n - 1) }
            let y = { (v: Double) in 4 + h * CGFloat(log(high / v) / log(high / low)) }
            let label = { (s: String) in Text(s).font(.system(size: 11)).foregroundStyle(Theme.subtext) }

            for v in ticks(low, high) {
                g.stroke(Path { $0.move(to: .init(x: left, y: y(v))); $0.addLine(to: .init(x: size.width, y: y(v))) }, with: .color(Theme.surface), lineWidth: 1)
                g.draw(label(short(v)), at: .init(x: left - 6, y: y(v)), anchor: .trailing)
            }
            // A year's label where it starts, leaving room between them.
            var end = -CGFloat.infinity
            for i in 1..<n where dates[i].prefix(4) != dates[i - 1].prefix(4) && x(i) - end > 52 && x(i) < size.width - 18 {
                g.draw(label(String(dates[i].prefix(4))), at: .init(x: x(i), y: size.height - 7))
                end = x(i)
            }
            let points = thinned(n, to: Int(w * 1.5))
            for (line, color, width, dash) in [(hold, Theme.subtext, 1.3, Theme.holdDash), (strategy, Theme.accent, 1.8, [])] {
                var p = Path()
                p.addLines(points.map { .init(x: x($0), y: y(max(line[$0], 1e-12) * 10_000)) })
                g.stroke(p, with: .color(color), style: .init(lineWidth: width, lineJoin: .round, dash: dash))
            }
        }
    }
}
