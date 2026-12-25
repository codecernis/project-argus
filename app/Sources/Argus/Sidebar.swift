import ArgusCore
import SwiftUI

/// Beside the chart: the stock in plain questions, or the strategies.
private let days = { let f = DateFormatter(); f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = "yyyy-MM-dd"; return f }()
var today: String { days.string(from: .now) }

struct Sidebar: View {
    @ObservedObject var m: Model
    let r: TickerResult
    /// Whether there's room to expand.
    let widens: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Choices(all: Tab.allCases.map { ($0, $0 == .stock && r.kind != "EQUITY" ? "Overview" : $0.rawValue) }, now: m.tab, symbol: { $0 == .stock ? symbol(kind: r.kind) : "list.bullet" }) { m.tab = $0 }
                Spacer(minLength: 0)
                if widens { Button { m.wide.toggle() } label: { Image(systemName: m.wide ? "chevron.right.2" : "chevron.left.2").font(.system(size: 11, weight: .semibold)).frame(width: 28, height: 28).background(Theme.surface, in: .circle).contentShape(.circle) }
                    .buttonStyle(PressStyle()).help(m.wide ? "Shrink the sidebar" : "Expand the sidebar").accessibilityLabel(m.wide ? "Shrink the sidebar" : "Expand the sidebar") }
            }.padding(10)
            Rectangle().fill(Theme.surface).frame(height: 1)
            ScrollViewReader { to in ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    let age = age(through: r.through, today: today)
                    if age.old { warning(age.text).font(.system(size: 12)) } else { quiet(age.text) }
                    switch m.tab {
                    case .stock: stock
                    case .strategies: strategies
                    }
                }.padding(12).frame(maxWidth: .infinity, alignment: .leading)
            }.id(m.tab)     // each tab starts at its top
            .onChange(of: m.selected) { _, now in if now != nil { withAnimation(Motion.open) { to.scrollTo("about", anchor: .top) } } }
            }
        }.card()
    }

    private func quiet(_ text: String) -> some View { Text(text).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }

    // MARK: The stock

    @ViewBuilder private var stock: some View {
        VStack(alignment: .leading, spacing: 4) {
            quiet("How long might you hold it?").help("This changes what comes first.")
            Choices(all: Horizon.allCases.map { ($0, $0.title) }, now: m.horizon) { m.horizon = $0 }
        }
        let all = questions(r, range: m.range, horizon: m.horizon, today: today)
        ForEach(Array(all.enumerated()), id: \.element.id) { i, q in chapter(q, first: i < 2) }
        explained("foot", r.company.map { "No score or advice. Yahoo's figures, \(day($0.date)), unchecked." } ?? "No score or advice.",
                  ["Argus doesn't score this or tell you to buy." + (r.company.map { " Company figures come from Yahoo, as of \(day($0.date)), and haven't been checked against the company's own reports." } ?? "")] + placed(r.notes).foot)
    }

    /// A short line, and the whole of it behind a "?".
    @ViewBuilder private func explained(_ id: String, _ short: String, _ long: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 4) { quiet(short); Spacer(minLength: 0); ask("help/\(id)", "this") }
            if m.open["help/\(id)"] ?? false { answer(long) }
        }
    }

    private func ask(_ key: String, _ name: String) -> some View {
        let on = m.open[key] ?? false
        return Button { withAnimation(Motion.open) { m.open[key] = !on } } label: {
            Image(systemName: on ? "questionmark.circle.fill" : "questionmark.circle").font(.system(size: 13)).foregroundStyle(on ? Theme.text : Theme.subtext).frame(width: 24, height: 20).contentShape(.rect)
        }.buttonStyle(PressStyle()).help("What this means").accessibilityLabel("How to read \(name)").accessibilityValue(on ? "Open" : "Closed")
    }

    private func answer(_ all: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) { ForEach(all, id: \.self) { Text($0).whole() } }
            .font(.system(size: 12)).lineSpacing(2).foregroundStyle(Theme.text.opacity(0.85)).padding(10).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.surface.opacity(0.45), in: .rect(cornerRadius: 8)).transition(Motion.arrive(from: -4))
    }

    private func chapter(_ q: Chapter, first: Bool) -> some View {
        let key = "\(m.horizon.rawValue)/\(q.id.rawValue)", on = m.open[key] ?? first
        let extra = q.metrics.filter(\.extra), more = "more/\(q.id.rawValue)", all = m.open[more] ?? false
        return VStack(alignment: .leading, spacing: 16) {
            Button { withAnimation(Motion.open) { m.open[key] = !on } } label: {
                HStack(spacing: 11) {
                    Image(systemName: q.id.symbol).font(.system(size: 14, weight: .medium)).frame(width: 32, height: 32).background(Theme.surface, in: .rect(cornerRadius: 9)).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(q.id.title).serif(15, .semibold)
                        quiet(q.short)
                    }
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext).rotationEffect(.degrees(on ? 180 : 0))
                }.contentShape(.rect)
            }.buttonStyle(.plain).accessibilityLabel("\(q.id.title) \(q.short)").accessibilityValue(on ? "Open" : "Closed").accessibilityAddTraits(.isHeader)
            if on {
                VStack(alignment: .leading, spacing: 18) {
                    ForEach(q.metrics.filter { !$0.extra }, id: \.name) { metric($0) }
                    if all { ForEach(extra, id: \.name) { metric($0) } }
                    if !extra.isEmpty {
                        Button { withAnimation(Motion.open) { m.open[more] = !all } } label: { Label(all ? "Less" : "\(extra.count) more", systemImage: all ? "minus" : "plus") }
                            .buttonStyle(Pill()).accessibilityLabel(all ? "Show less" : "Show \(extra.map(\.name).joined(separator: " and "))")
                    }
                }.transition(Motion.arrive(from: -6))
            }
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.base.opacity(0.55), in: .rect(cornerRadius: 12)).overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.surface.opacity(0.6))).clipShape(.rect(cornerRadius: 12))
    }

    private func metric(_ x: Metric) -> some View {
        let key = "help/\(x.name)"
        let more = (x.note == x.sentence ? [] : [x.sentence]) + (x.help.map { [$0] } ?? [])
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) { quiet(x.name); Spacer(minLength: 0); if !more.isEmpty { ask(key, x.name) } }
            VStack(alignment: .leading, spacing: 3) {
                if !x.drawn { Text(x.value).font(.system(size: 18, weight: .semibold)).monospacedDigit().whole() }
                if let note = x.note, !note.isEmpty { Text(note).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }
            }.textSelection(.enabled)
            // Read aloud, the sentence says what the picture shows.
            if let figure = x.figure { Picture(figure: figure).padding(.top, 5).accessibilityElement().accessibilityLabel("\(x.sentence) \(figure.spoken)") }
            if !more.isEmpty, m.open[key] ?? false { answer(more).textSelection(.enabled).padding(.top, 4) }
        }
    }

    // MARK: Strategies

    @ViewBuilder private var strategies: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(truth(r)).fontWeight(.semibold).whole()
            explained("rank", "Ordered by return for the bumps taken, not by money made. Covers the whole test, \(r.from.prefix(4)) to \(r.through.prefix(4)), not the chart's dates.",
                      ["A strategy is a fixed rule for when to hold it, and how much.", "The dashed mark on each bar is where just holding came to. It's the one to beat.", "Where something lost money, the thin line is zero and a hollow bar is a loss. For worst drop, shorter is gentler."])
        }
        ForEach(placed(r.notes).strategies, id: \.self) { warning($0).font(.system(size: 12)) }
        VStack(spacing: 2) {
            HStack(spacing: 10) {
                Path { $0.move(to: .init(x: 1, y: 0)); $0.addLine(to: .init(x: 1, y: 12)) }.stroke(Theme.text, style: Theme.mark).frame(width: 2, height: 12)
                Text("Just holding").padding(.leading, -4)
                Spacer(minLength: 0); Text("Made a year").frame(width: cell, alignment: .leading); Text("Worst drop").frame(width: cell, alignment: .leading) }
                .font(.system(size: 11)).foregroundStyle(Theme.subtext).padding(.horizontal, 10).accessibilityHidden(true)
            line("Just holding", "arrow.right", Theme.subtext, r.hold.measures, bold: true)
                .background(Theme.base.opacity(0.55), in: .rect(cornerRadius: 10)).padding(.bottom, 4)
                .accessibilityElement().accessibilityLabel("Just holding, the one to beat, \(percent(r.hold.measures.annual)) a year, \(percent(r.hold.measures.drop)) at worst")
            ForEach(Array(ranked(r.strategies).enumerated()), id: \.element.id) { i, s in row(i + 1, s) }
        }
        if let s = r.strategies.first(where: { $0.id == m.selected }) { about(s).id("about") } else if !r.strategies.isEmpty { quiet("Choose one to see what it does.") }
        ForEach(r.failed.sorted { $0.key < $1.key }, id: \.key) { id, why in warning(failedLine(id, why)).font(.system(size: 12)) }
    }

    private var cell: CGFloat { m.wide && widens ? 120 : 84 }

    private func row(_ rank: Int, _ s: Strategy) -> some View {
        let on = s.id == m.selected
        return Button { m.pick(s.id) } label: { line(s.name, symbol(strategy: s.id), color(s, in: r), s.measures, bold: on).contentShape(.rect) }
            .buttonStyle(Row(marked: on)).accessibilityLabel("Number \(rank), \(s.name), \(percent(s.measures.annual)) a year, \(percent(s.measures.drop)) at worst").accessibilityAddTraits(on ? .isSelected : [])
    }

    private func line(_ name: String, _ symbol: String, _ color: Color, _ x: Measures, bold: Bool) -> some View {
        let all = r.strategies.map(\.measures.annual) + [r.hold.measures.annual], top = max(0, all.max() ?? 0), low = min(0, all.min() ?? 0)
        return HStack(spacing: 10) {
            Image(systemName: symbol).font(.system(size: 13, weight: .semibold)).foregroundStyle(color).frame(width: 20)
            Text(name).fontWeight(bold ? .semibold : .regular).lineLimit(2).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
            Gauge(text: percent(x.annual), value: x.annual, holding: r.hold.measures.annual, low: low, high: top, color: Theme.text).frame(width: cell)
            Gauge(text: percent(x.drop), value: -x.drop, holding: -r.hold.measures.drop, low: 0, high: 1, color: Theme.grey).frame(width: cell)
        }.padding(.horizontal, 10).padding(.vertical, 8)
    }

    private func about(_ s: Strategy) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 11) {
                Image(systemName: symbol(strategy: s.id)).font(.system(size: 14, weight: .semibold)).foregroundStyle(color(s, in: r)).frame(width: 32, height: 32).background(Theme.surface, in: .rect(cornerRadius: 9)).accessibilityHidden(true)
                Text(s.name).serif(17, .semibold)
                Spacer(minLength: 0)
                ask("help/strategy", s.name)
            }
            if m.open["help/strategy"] ?? false {
                answer(["Its worst drop was \(percent(s.measures.drop)), against \(percent(r.hold.measures.drop)) for just holding."] + (s.windows.last.map { $0.setting.isEmpty ? [] : ["Setting in use: \($0.setting)"] } ?? []))
            }
            Text(s.description).whole()
            LineChart(lines: [Line(name: "Just holding", color: Theme.subtext, values: r.hold.balance, width: 1, dash: Theme.holdDash), Line(name: s.name, color: color(s, in: r), values: s.balance, width: 1.5)],
                      dates: r.dates, fit: [r.hold.balance] + r.strategies.map(\.balance), bare: true).frame(height: 90).accessibilityHidden(true)
            quiet("The whole test. The dashed line is just holding.")
            fact("Against just holding", against(s, r.hold))
            fact("Could it be luck?", luckText(s.luck))
            fact("What the test did last, \(day(s.now.decided))", s.now.reason)
        }.textSelection(.enabled).padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.base.opacity(0.55), in: .rect(cornerRadius: 12)).overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.surface.opacity(0.6))).transition(Motion.arrive(from: -6))
    }

    private func fact(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 1) { quiet(title); Text(text).whole() }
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
