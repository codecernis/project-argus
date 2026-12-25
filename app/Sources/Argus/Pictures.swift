import ArgusCore
import SwiftUI

/// Draws a figure. One light colour for the thing itself, grey for what it's compared with, blue only for "here".
/// No red or green, which would read as sell or buy.
/// A loss is hollow, so a long one can't pass for a large gain.
struct Picture: View {
    let figure: Figure

    var body: some View {
        switch figure {
        case .place(let at, let low, let high): place(at, low, high)
        case .dots(let all): dots(all)
        case .bars(let all): bars(all)
        case .columns(let all): columns(all)
        case .parts(let all): parts(all)
        case .dip(let values, let low, let back, let high, let bottom): Dip(values: values, low: low, back: back, high: high, bottom: bottom)
        case .ahead(let days, let estimate): ahead(days, estimate)
        }
    }

    private func small(_ text: String, _ color: Color = Theme.subtext) -> some View {
        Text(text).font(.system(size: 12)).monospacedDigit().foregroundStyle(color).lineLimit(1)
    }

    private func dot(_ main: Bool = true) -> some View {
        Circle().fill(main ? Theme.accent : Theme.grey).frame(width: 10, height: 10).overlay(Circle().stroke(Theme.mantle, lineWidth: 2))
    }

    private func track(at: Double, main: Bool = true) -> some View {
        GeometryReader { g in
            Capsule().fill(Theme.surface).frame(height: 4).frame(maxHeight: .infinity)
            dot(main).position(x: 5 + (g.size.width - 10) * min(1, max(0, at)), y: g.size.height / 2)
        }.frame(height: 12)
    }

    private func place(_ at: Double, _ low: String, _ high: String) -> some View {
        VStack(spacing: 3) {
            track(at: at)
            HStack { small("Low \(low)"); Spacer(); small("High \(high)") }
        }
    }

    private func dots(_ all: [Figure.Mark]) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 6) {
            ForEach(all, id: \.label) { x in
                GridRow { small(x.label, x.main ? Theme.text : Theme.subtext); track(at: x.size ?? 0.5, main: x.main); small(x.text, x.main ? Theme.text : Theme.subtext).gridColumnAlignment(.trailing) }
            }
        }
    }

    private func bars(_ all: [Figure.Mark]) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 7) {
            ForEach(all, id: \.label) { x in
                GridRow {
                    small(x.label, x.main ? Theme.text : Theme.subtext)
                    GeometryReader { g in
                        RoundedRectangle(cornerRadius: 3).fill(x.label == "Lost" ? .clear : x.main ? Theme.text : Theme.grey).strokeBorder(x.label == "Lost" ? Theme.text : .clear, lineWidth: 1.5).frame(width: max(x.size == 0 ? 0 : 2, g.size.width * min(1, abs(x.size ?? 0))))
                    }.frame(height: 8)
                    small(x.text, x.main ? Theme.text : Theme.subtext).gridColumnAlignment(.trailing)
                }
            }
        }
    }

    private func columns(_ all: [Figure.Mark]) -> some View {
        let up = all.compactMap(\.size).max().map { max(0, $0) } ?? 0, down = all.compactMap(\.size).min().map { max(0, -$0) } ?? 0, tall = 40.0
        return HStack(alignment: .top, spacing: 8) {
            ForEach(Array(all.enumerated()), id: \.offset) { _, x in
                let size = x.size ?? 0
                VStack(spacing: 3) {
                    small(x.text, x.main ? Theme.text : Theme.subtext).minimumScaleFactor(0.8)
                    VStack(spacing: 0) {
                        Color.clear.frame(height: tall * (up - max(0, size)))
                        column(x, tall * max(0, size), top: true)
                        Rectangle().fill(Theme.grey).frame(height: 1)
                        column(x, tall * max(0, -size), top: false)
                        Color.clear.frame(height: tall * (down - max(0, -size)))
                    }
                    small(x.label)
                }.frame(maxWidth: .infinity).padding(.leading, x.apart ? 10 : 0)
            }
        }
    }

    private func column(_ x: Figure.Mark, _ height: Double, top: Bool) -> some View {
        let r = min(3, height / 2)
        let color = x.main ? Theme.text : Theme.grey
        return UnevenRoundedRectangle(topLeadingRadius: top ? r : 0, bottomLeadingRadius: top ? 0 : r, bottomTrailingRadius: top ? 0 : r, topTrailingRadius: top ? r : 0)
            .fill(top ? color : .clear).strokeBorder(top ? .clear : color, lineWidth: 1.5).frame(maxWidth: 34).frame(height: height > 0 ? max(1, height) : 0)
    }

    private func parts(_ all: [Double]) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            GeometryReader { g in
                HStack(spacing: 2) {
                    ForEach(Array(all.enumerated()), id: \.offset) { _, v in RoundedRectangle(cornerRadius: 3).fill(Theme.text).frame(width: max(2, g.size.width * v - 2)) }
                    RoundedRectangle(cornerRadius: 3).strokeBorder(Theme.grey)
                }
            }.frame(height: 10)
            HStack { small("Top \(all.count)", Theme.text); Spacer(); small("Everything else") }
        }
    }

    private func ahead(_ days: Int, _ estimate: Bool) -> some View {
        let at = Double(days) / 183
        return VStack(spacing: 3) {
            GeometryReader { g in
                Capsule().fill(Theme.surface).frame(height: 4).frame(maxHeight: .infinity)
                ForEach(1..<6) { Rectangle().fill(Theme.grey).frame(width: 1, height: 8).position(x: g.size.width * Double($0) / 6, y: g.size.height / 2) }
                Circle().fill(Theme.grey).frame(width: 8, height: 8).position(x: 4, y: g.size.height / 2)
                Circle().fill(estimate ? Theme.mantle : Theme.accent).stroke(Theme.accent, lineWidth: 2).frame(width: 10, height: 10).position(x: 6 + (g.size.width - 12) * min(1, at), y: g.size.height / 2)
            }.frame(height: 12)
            HStack { small("Today"); Spacer(); small("6 months") }
        }
    }
}

/// The real prices through a fall, under a dashed line where it started. The floor is always nothing left, so a small fall looks small.
private struct Dip: View {
    let values: [Double], low: Int, back: Bool, high, bottom: String

    var body: some View {
        VStack(spacing: 3) {
            Canvas { g, size in
                guard values.count > 1, let most = values.max(), most > 0 else { return }
                let x = { (i: Int) in 4 + (size.width - 8) * CGFloat(i) / CGFloat(values.count - 1) }
                let y = { (v: Double) in 5 + (size.height - 10) * CGFloat((most - v) / most) }
                var line = Path()
                line.addLines(values.indices.map { CGPoint(x: x($0), y: y(values[$0])) })
                var gap = line
                gap.addLine(to: .init(x: x(values.count - 1), y: y(1)))
                gap.addLine(to: .init(x: x(0), y: y(1)))
                g.fill(gap, with: .color(Theme.grey.opacity(0.22)))
                g.stroke(Path { $0.move(to: .init(x: 0, y: y(1))); $0.addLine(to: .init(x: size.width, y: y(1))) }, with: .color(Theme.grey), style: .init(lineWidth: 1, dash: [3, 3]))
                g.stroke(Path { $0.move(to: .init(x: 0, y: y(0))); $0.addLine(to: .init(x: size.width, y: y(0))) }, with: .color(Theme.surface), lineWidth: 1)
                g.stroke(line, with: .color(Theme.text), style: .init(lineWidth: 1.5, lineJoin: .round))
                let at = CGRect(x: x(low) - 4, y: y(values[low]) - 4, width: 8, height: 8)
                g.fill(Path(ellipseIn: at.insetBy(dx: -2, dy: -2)), with: .color(Theme.mantle))
                g.fill(Path(ellipseIn: at), with: .color(Theme.accent))
            }.frame(height: 60)
            // The lowest is named under its dot, as near as the words at each end allow.
            GeometryReader { g in
                Text(high)
                Text(bottom).foregroundStyle(Theme.text).fixedSize().position(x: min(g.size.width - 118, max(104, 4 + (g.size.width - 8) * CGFloat(low) / CGFloat(max(1, values.count - 1)))), y: 7)
                Text(back ? "Back level" : "Not back yet").frame(maxWidth: .infinity, alignment: .trailing)
            }.frame(height: 14).font(.system(size: 12)).monospacedDigit().foregroundStyle(Theme.subtext).lineLimit(1)
        }
    }
}

/// A line for a tile: no scale, no labels.
struct Spark: View {
    let values: [Double]

    var body: some View {
        Canvas { g, size in
            let at = heights(values)
            guard at.count > 1 else { return }
            var line = Path()
            line.addLines(at.enumerated().map { CGPoint(x: size.width * CGFloat($0) / CGFloat(at.count - 1), y: 2 + (size.height - 4) * CGFloat(1 - $1)) })
            var under = line
            under.addLine(to: .init(x: size.width, y: size.height))
            under.addLine(to: .init(x: 0, y: size.height))
            g.fill(under, with: .linearGradient(Gradient(colors: [Theme.text.opacity(0.18), .clear]), startPoint: .zero, endPoint: .init(x: 0, y: size.height)))
            g.stroke(line, with: .color(Theme.text), style: .init(lineWidth: 1.5, lineJoin: .round))
        }.accessibilityHidden(true)
    }
}
