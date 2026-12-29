import ArgusCore
import SwiftUI

struct Line {
    let name: String, color: Color, values: [Double]     // the last value is on the last date
    var width = 1.6, dash: [CGFloat] = []
    /// Shaded underneath, with a dot at its end.
    var filled = false
    /// Draws itself across when it appears, and fades when it goes. Another word here makes it draw again.
    var traced: String?
    /// The strategy it belongs to, opened by clicking it.
    var id: String?
    /// Thin and grey until it's pointed at.
    var faint = false
    var key: String { "\(name)/\(traced ?? "")" }
}

private struct Trace: View {
    let line: Line, path: Path
    @StateObject private var far = Box(0.0)
    var body: some View {
        path.trim(from: 0, to: Motion.reduced ? 1 : far.value).stroke(line.color, style: .init(lineWidth: line.width, lineJoin: .round))
            .onAppear { withAnimation(Motion.trace) { far.value = 1 } }
    }
}

/// Which day the pointer is on, and the line it's close to.
private struct Under: Equatable { var day: Int, line: String? }
private final class Pointer: ObservableObject { let at = Box<Under?>(nil) }


private struct Reading<Shown: View>: View {
    @ObservedObject var at: Box<Under?>
    @ViewBuilder let shown: (Under) -> Shown
    var body: some View { if let i = at.value { shown(i) } }
}

/// Lines on a log scale that all end on the last date. Shorter ones start later.
struct LineChart: View {
    let lines: [Line], dates: [String]
    /// What the scale has to fit, so picking a strategy doesn't make the others jump.
    let fit: [[Double]]
    var bare = false
    /// How a value under the pointer is written.
    var say: (Double) -> String = short
    /// Lines end in a tag with their name, where there's room.
    var tagged = false
    /// The label by the pointer is only as wide as its names and figures, for short names on a narrow chart.
    var snug = false
    /// For screenshots: the pointer is this far across, from 0 to 1, and by this strategy's line.
    var pointed: Double?
    var marked: String?
    var pick: (String) -> Void = { _ in }
    /// Held but not watched, so pointing redraws only what's under the pointer.
    @StateObject private var pointer = Pointer()
    private let left: CGFloat = 50, bottom: CGFloat = 20
    /// Room for the longest name.
    private var tag: CGSize { .init(width: min(138, 24 + 7 * CGFloat(lines.filter { !$0.faint }.map(\.name.count).max() ?? 0)), height: 21) }

    var body: some View {
        GeometryReader { space in
            let size = space.size, tags = tagged && size.width >= 600, plot = Plot(count: dates.count, fit: fit, left: bare ? 0 : left, width: size.width - (bare ? 0 : left + (tags ? tag.width + 22 : 8)), height: size.height - (bare ? 0 : bottom) - 8)
            ZStack(alignment: .topLeading) {
                Canvas { g, size in draw(g, size, plot) }
                ZStack {
                    ForEach(lines.filter { $0.traced != nil && $0.values.count > 1 }, id: \.key) { Trace(line: $0, path: path($0, plot)).transition(.asymmetric(insertion: .identity, removal: .opacity)) }
                }.animation(.easeOut(duration: 0.25), value: lines.map(\.key)).allowsHitTesting(false)
                if !bare { Reading(at: pointer.at) { u in if let line = lines.first(where: { $0.id != nil && $0.id == u.line }) { path(line, plot).stroke(line.color, style: .init(lineWidth: 2.75, lineJoin: .round)).allowsHitTesting(false) } } }
                if tags { ends(plot, size) }
                if !bare { Reading(at: pointer.at) { u in if dates.indices.contains(u.day) { reading(u, plot, size) } } }
            }
            .contentShape(.rect)
            .onAppear { if let pointed { pointer.at.value = Under(day: Int(pointed * Double(dates.count - 1)), line: marked) } }
            .onContinuousHover { phase in
                guard !bare, dates.count > 1 else { return }
                var under: Under?
                // Over the tags, it's reading them, not a day.
                if case .active(let p) = phase { under = beneath(p, plot) }
                if pointer.at.value != under { pointer.at.value = under }
            }
            .onTapGesture { if let id = beneath($0, plot)?.line { pick(id) } }
        }
    }

    private func beneath(_ p: CGPoint, _ plot: Plot) -> Under? {
        guard !dates.isEmpty, p.x <= plot.left + plot.width + 8 else { return nil }
        let i = min(max(0, Int(((p.x - plot.left) / plot.width * CGFloat(dates.count - 1)).rounded())), dates.count - 1)
        return Under(day: i, line: closest(to: p.y, on: i, plot))
    }

    /// The strategy whose line runs within 8 points of the pointer.
    private func closest(to y: CGFloat, on i: Int, _ plot: Plot) -> String? {
        let near = lines.compactMap { line -> (String, CGFloat)? in
            let j = i - (dates.count - line.values.count)
            guard let id = line.id, line.values.indices.contains(j) else { return nil }
            return (id, abs(plot.y(line.values[j]) - y))
        }.min { $0.1 < $1.1 }
        return near.flatMap { $0.1 <= 8 ? $0.0 : nil }
    }

    /// The name of each line that isn't faint, beside its end, joined to it where it had to move.
    private func ends(_ plot: Plot, _ size: CGSize) -> some View {
        let named = lines.filter { !$0.faint && !$0.values.isEmpty }, x = plot.left + plot.width
        let at = named.map { plot.y($0.values.last!) }
        let spots = tagSpots(at.map { $0 - tag.height / 2 }, height: tag.height + 3, in: 0...max(plot.height + 8, (tag.height + 3) * CGFloat(named.count)))
        return ZStack(alignment: .topLeading) {
            ForEach(Array(named.enumerated()), id: \.element.key) { i, line in
                Path { $0.move(to: .init(x: x + 1, y: at[i])); $0.addLine(to: .init(x: x + 20, y: spots[i] + tag.height / 2)) }.stroke(line.color.opacity(0.7), style: .init(lineWidth: 1, dash: line.dash.isEmpty ? [] : [3, 2])).allowsHitTesting(false)
                Button { if let id = line.id { pick(id) } } label: {
                    Text(line.name).font(.system(size: 11, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85).foregroundStyle(Theme.text)
                        .padding(.horizontal, 8).frame(height: tag.height).background(line.color.opacity(0.24), in: .capsule).overlay(RoundedRectangle(cornerRadius: tag.height / 2 - 0.1, style: .circular).strokeBorder(line.color, style: .init(lineWidth: 1, dash: line.dash.isEmpty ? [] : [3, 2])))
                        .frame(maxWidth: tag.width, alignment: .leading).contentShape(.rect)
                }.buttonStyle(PressStyle()).allowsHitTesting(line.id != nil).offset(x: x + 20, y: spots[i])
            }
        }.frame(width: size.width, height: size.height, alignment: .topLeading)
    }

    private struct Plot {
        let count: Int, left, width, height: CGFloat, low, high: Double
        init(count: Int, fit: [[Double]], left: CGFloat, width: CGFloat, height: CGFloat) {
            var low = Double.infinity, high = 0.0
            for line in fit { for v in line where v > 0 { low = min(low, v); high = max(high, v) } }
            if !(low < .infinity) { low = 1; high = 1 }
            if high / low < 1.02 { low *= 0.99; high *= 1.01 }
            (self.count, self.left, self.width, self.height, self.low, self.high) = (count, left, max(1, width), max(1, height), low, high)
        }
        func x(_ i: Int) -> CGFloat { left + width * CGFloat(i) / CGFloat(max(1, count - 1)) }
        func y(_ v: Double) -> CGFloat { 4 + height * CGFloat(log(high / max(v, low)) / log(high / low)) }
    }

    private func draw(_ g: GraphicsContext, _ size: CGSize, _ plot: Plot) {
        let n = dates.count
        guard n > 1 else { return }
        if !bare {
            let label = { (s: String) in Text(s).font(.system(size: 12)).foregroundStyle(Theme.subtext) }
            for v in ticks(plot.low, plot.high) {
                g.stroke(Path { $0.move(to: .init(x: left, y: plot.y(v))); $0.addLine(to: .init(x: min(size.width, plot.left + plot.width + 8), y: plot.y(v))) }, with: .color(Theme.surface), lineWidth: 1)
                g.draw(label(short(v)), at: .init(x: left - 6, y: plot.y(v)), anchor: .trailing)
            }
            // Each year's or month's name where it starts, leaving room between them.
            var end = -CGFloat.infinity
            for (i, text) in dateLabels(dates, most: max(1, Int(plot.width / 56))) where plot.x(i) - end > 56 && plot.x(i) > left + 14 && plot.x(i) < plot.left + plot.width - 10 {
                g.draw(label(text), at: .init(x: plot.x(i), y: size.height - 7))
                end = plot.x(i)
            }
        }
        for line in lines.filter(\.faint) + lines.filter({ !$0.faint }) where line.values.count > 1 && line.traced == nil {
            let offset = n - line.values.count, p = path(line, plot)
            if line.filled {
                var under = p
                under.addLine(to: .init(x: plot.x(n - 1), y: 4 + plot.height))
                under.addLine(to: .init(x: plot.x(offset), y: 4 + plot.height))
                g.fill(under, with: .linearGradient(Gradient(colors: [line.color.opacity(0.16), line.color.opacity(0)]), startPoint: .init(x: 0, y: 4), endPoint: .init(x: 0, y: 4 + plot.height)))
                let end = CGPoint(x: plot.x(n - 1), y: plot.y(line.values.last!))
                g.fill(Path(ellipseIn: .init(x: end.x - 6, y: end.y - 6, width: 12, height: 12)), with: .color(line.color.opacity(0.25)))
                g.fill(Path(ellipseIn: .init(x: end.x - 3, y: end.y - 3, width: 6, height: 6)), with: .color(line.color))
            }
            g.stroke(p, with: .color(line.faint ? Theme.grey.opacity(0.45) : line.color), style: .init(lineWidth: line.faint ? 1 : line.width, lineJoin: .round, dash: line.dash))
        }
    }

    private func path(_ line: Line, _ plot: Plot) -> Path {
        let offset = dates.count - line.values.count
        return Path { $0.addLines(thinned(line.values, to: Int(plot.width * 1.5)).map { .init(x: plot.x($0 + offset), y: plot.y(line.values[$0])) }) }
    }

    /// Where the lines run within `reach` of the pointer, about every 2 points across.
    private func near(_ x: CGFloat, _ reach: CGFloat, _ plot: Plot) -> [CGPoint] {
        let each = plot.width / CGFloat(max(1, dates.count - 1)), step = max(1, Int(2 / each))
        let from = max(0, Int((x - reach - plot.left) / each)), to = min(dates.count - 1, Int((x + reach - plot.left) / each) + 1)
        guard from <= to else { return [] }
        return lines.flatMap { line in
            stride(from: from, through: to, by: step).compactMap { i in
                let j = i - (dates.count - line.values.count)
                return line.values.indices.contains(j) ? CGPoint(x: plot.x(i), y: plot.y(line.values[j])) : nil
            }
        }
    }

    /// The date and values under the pointer. Faint lines are left out, except the one that's pointed at.
    private func reading(_ under: Under, _ plot: Plot, _ size: CGSize) -> some View {
        let i = under.day, lines = lines.filter { !$0.faint || $0.id == under.line }
        // Wide enough for a strategy's name. The price alone needs less.
        let x = plot.x(i), shown = lines.filter { i >= dates.count - $0.values.count }.count
        // From the highest figures and not this day's, or it would change width as the pointer moves.
        let width = snug ? labelWidth(names: lines.map(\.name), longest: lines.map { say($0.values.max() ?? 0).count }.max() ?? 0) : lines.count > 1 ? 252 : 180
        let label = CGSize(width: width, height: 32 + 18 * CGFloat(shown))
        let spot = labelSpot(at: x, label: label, in: .init(width: size.width, height: plot.height + 8), over: near(x, label.width + 20, plot))
        return ZStack(alignment: .topLeading) {
            Rectangle().fill(Theme.subtext.opacity(0.6)).frame(width: 1, height: plot.height).offset(x: x, y: 4)
            ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                let j = i - (dates.count - line.values.count)
                if line.values.indices.contains(j) { Circle().fill(line.color).stroke(Theme.mantle, lineWidth: 2).frame(width: 8, height: 8).position(x: x, y: plot.y(line.values[j])) }
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(day(dates[i])).fontWeight(.semibold)
                ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                    let j = i - (dates.count - line.values.count)
                    if line.values.indices.contains(j) {
                        HStack(spacing: 6) {
                            Capsule().fill(line.color).frame(width: 12, height: 3)
                            Text(line.name).fontWeight(line.id != nil && line.id == under.line ? .bold : .regular)
                            Spacer(minLength: 6)
                            Text(say(line.values[j])).monospacedDigit()
                        }
                    }
                }
            }
            .font(.system(size: 12)).padding(8).frame(width: label.width, height: label.height)
            .background(Theme.base.opacity(0.95), in: .rect(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Theme.surface)).shadow(color: .black.opacity(0.3), radius: 8, y: 3)
            .offset(x: spot.x, y: spot.y)
        }.allowsHitTesting(false)
    }
}
