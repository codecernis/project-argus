import ArgusCore
import SwiftUI

/// The stock in plain questions, in two columns.
struct Questions: Explains {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        VStack(alignment: .leading, spacing: Space.cards) {
            let ask = Text("How long might you hold it?").foregroundStyle(Theme.subtext).lineLimit(1).fixedSize()
            let choices = Choices(all: Horizon.allCases.map { ($0, $0.title) }, now: m.horizon) { m.horizon = $0 }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { ask; choices }
                VStack(alignment: .leading, spacing: 8) { ask; choices }
            }.help("This changes what comes first.")
            let all = questions(r, range: m.range, horizon: m.horizon, today: today)
            Columns { ForEach(Array(all.enumerated()), id: \.element.id) { i, q in chapter(q, first: i < 2) } }
            explained("foot", r.company.map { "No score or advice. Yahoo's figures, \(day($0.date)), unchecked." } ?? "No score or advice.",
                      ["Argus doesn't score this or tell you to buy." + (r.company.map { " Company figures come from Yahoo, as of \(day($0.date)), and haven't been checked against the company's own reports." } ?? "")] + placed(r.notes).foot)
        }
    }

    private func chapter(_ q: Chapter, first: Bool) -> some View {
        let key = "\(m.horizon.rawValue)/\(q.id.rawValue)", on = m.open[key] ?? first
        let extra = q.metrics.filter(\.extra), more = "more/\(q.id.rawValue)", all = m.open[more] ?? false
        return Fold(q.id.title, q.short, symbol: q.id.symbol, tint: Tint.of(q.id), pills: pills(r, q.id, range: m.range, today: today), on: on, toggle: { m.open[key] = !on }) {
            ForEach(q.metrics.filter { !$0.extra }, id: \.name) { metric($0) }
            if all { ForEach(extra, id: \.name) { metric($0) } }
            if !extra.isEmpty {
                Button { withAnimation(Motion.open) { m.open[more] = !all } } label: { Label(all ? "Less" : "\(extra.count) more", systemImage: all ? "minus" : "plus") }
                    .buttonStyle(Pill()).accessibilityLabel(all ? "Show less" : "Show \(extra.map(\.name).joined(separator: " and "))")
            }
        }
    }

    private func metric(_ x: Metric) -> some View {
        let key = "help/\(x.name)"
        let more = (x.note == x.sentence ? [] : [x.sentence]) + (x.help.map { [$0] } ?? [])
        return VStack(alignment: .leading, spacing: 4) {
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
}

/// A card that opens and closes under its header.
struct Fold<Content: View>: View {
    let title, short, symbol: String, tint: Color, pills: [Badge], on: Bool, toggle: () -> Void, content: Content

    init(_ title: String, _ short: String, symbol: String, tint: Color = Theme.text, pills: [Badge] = [], on: Bool, toggle: @escaping () -> Void, @ViewBuilder content: () -> Content) {
        (self.title, self.short, self.symbol, self.tint, self.pills, self.on, self.toggle, self.content) = (title, short, symbol, tint, pills, on, toggle, content())
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            Button { withAnimation(Motion.open) { toggle() } } label: {
                HStack(spacing: 11) {
                    Image(systemName: symbol).font(.system(size: 14, weight: .medium)).foregroundStyle(tint).frame(width: 32, height: 32).background(tint.opacity(0.15), in: .rect(cornerRadius: 9)).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(title).serif(15, .semibold)
                        quiet(short)
                    }
                    Spacer(minLength: 4)
                    Image(systemName: "chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext).rotationEffect(.degrees(on ? 180 : 0))
                }.contentShape(.rect)
            }.buttonStyle(.plain).accessibilityLabel("\(title) \(short)").accessibilityValue(on ? "Open" : "Closed").accessibilityAddTraits(.isHeader)
            if !pills.isEmpty { Chips { ForEach(pills, id: \.text) { Chip($0, tint) } }.padding(.top, -4) }
            if on { VStack(alignment: .leading, spacing: Space.figures) { content }.transition(Motion.arrive(from: -6)) }
        }
        .padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14).clipShape(.rect(cornerRadius: 14))
    }
}

/// One column where it's narrow. Otherwise two, filled left, right, left, right. Each packs upwards on its own, so opening one card leaves no hole beside it.
struct Columns: Layout {
    private func place(_ all: Subviews, _ width: Double) -> (at: [CGPoint], height: Double) {
        var next = twoColumns(width) ? [0.0, 0.0] : [0.0], at: [CGPoint] = []
        for (i, one) in all.enumerated() {
            let column = i % next.count
            at.append(.init(x: column == 0 ? 0 : width - columnWidth(width), y: next[column]))
            next[column] += one.sizeThatFits(.init(width: columnWidth(width), height: nil)).height + Space.cards
        }
        return (at, max(0, next.max()! - Space.cards))
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.replacingUnspecifiedDimensions(by: .init(width: 800, height: 0)).width
        return .init(width: width, height: place(subviews, width).height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (one, at) in zip(subviews, place(subviews, bounds.width).at) {
            one.place(at: .init(x: bounds.minX + at.x, y: bounds.minY + at.y), proposal: .init(width: columnWidth(bounds.width), height: nil))
        }
    }
}
