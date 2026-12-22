import ArgusCore
import SwiftUI

/// One ticker: its chart, the table, and what the picked strategy is doing.
struct Detail: View {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        GeometryReader { space in
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    header
                    if let s = r.strategies.first(where: { $0.id == m.selected }) {
                        chart(s).frame(height: min(320, max(180, space.size.height * 0.32)))
                        table
                        failed
                        about(s)
                    } else {
                        table
                        failed
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(r.ticker).font(.system(size: 22, weight: .bold))
                Text(r.name).font(.system(size: 15)).whole()
                Spacer(minLength: 8)
                if earlierDay(r.ran, now: .now) {
                    Button("Test again") { m.test(r.ticker) }.controlSize(.small).disabled(m.running != nil).accessibilityLabel("Test \(r.ticker) again")
                }
            }
            Text("Tested \(day(r.from)) to \(day(r.through)), from \(r.years.formatted(.number.precision(.fractionLength(0...1)))) years of prices · \(r.currency)")
                .foregroundStyle(Theme.subtext).whole()
            ForEach(r.notes, id: \.self) { warning($0).font(.system(size: 12)) }
        }
    }

    private func chart(_ s: Strategy) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 14) {
                Text("Growth of 10,000").fontWeight(.semibold)
                Spacer(minLength: 0)
                key(s.name, Theme.accent, [])
                key("Just holding", Theme.subtext, Theme.holdDash)
            }.font(.system(size: 12))
            GrowthChart(strategy: s.balance, hold: r.hold.balance, dates: r.dates)
                .accessibilityLabel("Chart, log scale. 10,000 grew to \(short(10_000 * s.balance.last!)) with \(s.name), and \(short(10_000 * r.hold.balance.last!)) just holding.")
        }.padding(12).card()
    }

    private func key(_ name: String, _ color: Color, _ dash: [CGFloat]) -> some View {
        HStack(spacing: 5) {
            Path { $0.move(to: .init(x: 0, y: 4)); $0.addLine(to: .init(x: 22, y: 4)) }.stroke(color, style: .init(lineWidth: 2, dash: dash)).frame(width: 22, height: 8)
            Text(name)
        }
    }

    private var table: some View {
        VStack(spacing: 1) {
            row(["Strategy", "Return for risk", "Per year", "Worst drop", "Luck", "Verdict"], icon: nil)
                .font(.system(size: 11)).foregroundStyle(Theme.subtext)
            row(["Just holding"] + numbers(r.hold.measures) + ["—", "The one to beat"], icon: nil)
                .foregroundStyle(Theme.subtext).background(Theme.surface.opacity(0.5), in: .rect(cornerRadius: 6))
            ForEach(ranked(r.strategies)) { s in
                let on = s.id == m.selected
                let cells = [s.name] + numbers(s.measures) + [luckText(s.luck), s.verdict.word]
                Button { m.selected = s.id } label: {
                    row(cells, icon: s.verdict == .beats ? "checkmark.circle.fill" : s.verdict == .maybe ? "questionmark.circle" : "minus.circle")
                        .fontWeight(on ? .semibold : .regular)
                        .background(on ? Theme.accent.opacity(0.22) : .clear, in: .rect(cornerRadius: 6))
                        .overlay(alignment: .leading) { if on { Capsule().fill(Theme.accent).frame(width: 3).padding(.vertical, 5) } }
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("\(s.name). Return for risk \(cells[1]), per year \(cells[2]), worst drop \(cells[3]), luck \(s.luck == nil ? "not measured" : cells[4]). \(s.verdict.word).")
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }.padding(6).card()
    }

    private func numbers(_ x: Measures) -> [String] { [score(x.risk), percent(x.annual), percent(x.drop)] }

    /// Fixed widths for the short columns; name, luck and verdict share the rest and wrap.
    private func row(_ cells: [String], icon: String?) -> some View {
        HStack(spacing: 8) {
            Text(cells[0]).whole().frame(maxWidth: .infinity, alignment: .leading)
            ForEach(1..<4, id: \.self) { i in
                Text(cells[i]).monospacedDigit().multilineTextAlignment(.trailing).whole().frame(width: i == 1 ? 64 : 60, alignment: .trailing)
            }
            Text(cells[4]).whole().frame(maxWidth: .infinity, alignment: .leading).padding(.leading, 8)
            HStack(spacing: 4) {
                if let icon { Image(systemName: icon).accessibilityHidden(true) }
                Text(cells[5]).whole()
            }.frame(width: 150, alignment: .leading)
        }.padding(.horizontal, 10).padding(.vertical, 6)
    }

    @ViewBuilder private var failed: some View {
        ForEach(r.failed.sorted { $0.key < $1.key }, id: \.key) { id, why in warning(failedLine(id, why)).font(.system(size: 12)) }
    }

    private func about(_ s: Strategy) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(s.name).font(.system(size: 15, weight: .semibold))
            Text(s.description).foregroundStyle(Theme.subtext).whole()
            HStack(alignment: .top, spacing: 24) {
                fact("Latest decision, \(day(s.now.decided))", s.now.reason)
                if let setting = s.windows.last?.setting, !setting.isEmpty { fact("Setting in use", setting) }
            }
            if let promised = s.promised { Text(promisedText(promised, s.measures.risk)).whole() }
        }.textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(12).card()
    }

    private func fact(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title).font(.system(size: 11)).foregroundStyle(Theme.subtext)
            Text(text).whole()
        }
    }
}
