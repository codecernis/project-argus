import ArgusCore
import SwiftUI

extension Verdict {
    var icon: String { switch self { case .beats: "checkmark.circle.fill"; case .maybe: "questionmark.circle"; case .no: "minus.circle" } }
}

/// One ticker: how it did overall, its price with the strategies over it, and a small chart of each.
struct Detail: View {
    @ObservedObject var m: Model
    let r: TickerResult

    private var picked: Strategy? { m.hidden ? nil : r.strategies.first { $0.id == m.selected } }
    private func color(_ s: Strategy) -> Color { Theme.lines[(r.strategies.firstIndex { $0.id == s.id } ?? 0) % Theme.lines.count] }
    private func worth(_ s: Strategy) -> [Double] { s.balance.map { $0 * r.price.start } }

    var body: some View {
        GeometryReader { space in
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    header
                    overall
                    price.frame(height: min(700, max(250, space.size.height * (m.hidden ? 0.7 : 0.47))))
                    if !m.hidden {
                        small
                        ForEach(r.failed.sorted { $0.key < $1.key }, id: \.key) { id, why in warning(failedLine(id, why)).font(.system(size: 12)) }
                        if let picked { about(picked) }
                    }
                    Text("A test on past prices, not advice to buy or sell. Return for risk is the yearly return divided by how much it swings. Old prices are lowered for splits and dividends, and equal steps up the chart are equal gains in %.")
                        .font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Button { m.back() } label: { Label("Search", systemImage: "chevron.left") }.keyboardShortcut(.cancelAction).accessibilityLabel("Back to search")
                Text(r.ticker).font(.system(size: 22, weight: .bold))
                Text(r.name).font(.system(size: 15)).whole()
                Spacer(minLength: 8)
                if earlierDay(r.ran, now: .now) {
                    Button("Test again") { m.test(Found(ticker: r.ticker, name: r.name)) }.accessibilityLabel("Test \(r.ticker) again with the newest prices")
                }
            }
            ForEach(r.notes, id: \.self) { warning($0).font(.system(size: 12)) }
        }
    }

    private var overall: some View {
        HStack(alignment: .top, spacing: 12) {
            block("Just holding", nil, percent(r.hold.measures.annual) + " a year", "Worst drop \(percent(r.hold.measures.drop))", "Return for risk \(score(r.hold.measures.risk))")
            if !m.hidden, let s = picked ?? ranked(r.strategies).first {
                block(picked == nil ? "Best for the risk: \(s.name)" : s.name, color(s), percent(s.measures.annual) + " a year", "Worst drop \(percent(s.measures.drop))", "Return for risk \(score(s.measures.risk))")
                VStack(alignment: .leading, spacing: 3) {
                    Text("Verdict").font(.system(size: 11)).foregroundStyle(Theme.subtext)
                    Label(s.verdict.word, systemImage: s.verdict.icon).font(.system(size: 17, weight: .semibold)).whole()
                    if s.verdict != .no, s.measures.annual < r.hold.measures.annual { Text("It made less than holding").font(.system(size: 12)).foregroundStyle(Theme.subtext) }
                    if s.luck != nil { Text("Its timing was \(luckText(s.luck))").font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
        }.padding(12).card().accessibilityElement(children: .combine)
    }

    private func block(_ title: String, _ color: Color?, _ big: String, _ rest: String...) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                if let color { Capsule().fill(color).frame(width: 12, height: 3) }
                Text(title).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
            }
            Text(big).font(.system(size: 17, weight: .semibold)).monospacedDigit()
            ForEach(rest, id: \.self) { Text($0).font(.system(size: 12)).foregroundStyle(Theme.subtext) }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private var price: some View {
        let shown = m.hidden ? [] : picked.map { [$0] } ?? r.strategies
        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("Price since \(day(r.price.dates[0]))").fontWeight(.semibold)
                Text("\(r.currency)\(m.hidden ? "" : ". Strategies start with one share's worth on \(day(r.from))")").foregroundStyle(Theme.subtext).lineLimit(2).whole()
                Spacer(minLength: 0)
                if picked != nil { Button("Show all") { m.selected = nil }.accessibilityLabel("Show all strategies") }
                Button(m.hidden ? "Show strategies" : "Hide strategies") { m.hidden.toggle() }
            }.font(.system(size: 12)).controlSize(.small)
            LineChart(lines: [Line(name: "Price", color: Theme.text, values: r.price.close, width: 2)] + shown.map { Line(name: $0.name, color: color($0), values: worth($0)) },
                      dates: r.price.dates, fit: [r.price.close] + (m.hidden ? [] : r.strategies.map(worth)))
                .accessibilityElement().accessibilityLabel("Price chart in \(r.currency) since \(day(r.price.dates[0])), log scale, from \(short(r.price.close[0])) to \(short(r.price.close.last!)). " + shown.map { "\($0.name) ends at \(short(worth($0).last!))." }.joined(separator: " "))
        }.padding(12).card()
    }

    private var small: some View {
        let fit = [r.hold.balance] + r.strategies.map(\.balance)
        return HStack(alignment: .top, spacing: 10) {
            ForEach(r.strategies) { s in
                let on = s.id == picked?.id
                Button { m.pick(s.id) } label: {
                    VStack(alignment: .leading, spacing: 5) {
                        HStack(spacing: 5) {
                            Capsule().fill(color(s)).frame(width: 12, height: 3)
                            Text(s.name).font(.system(size: 12, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85)
                        }
                        LineChart(lines: [Line(name: "Just holding", color: Theme.subtext, values: r.hold.balance, width: 1, dash: Theme.holdDash), Line(name: s.name, color: color(s), values: s.balance, width: 1.5)],
                                  dates: r.dates, fit: fit, bare: true).frame(height: 64)
                        Text("\(percent(s.measures.annual)) a year").monospacedDigit()
                        Label(s.verdict.word, systemImage: s.verdict.icon).font(.system(size: 11)).foregroundStyle(Theme.subtext).labelStyle(.titleAndIcon).whole()
                    }
                    .padding(10).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .background(on ? Theme.surface : Theme.mantle, in: .rect(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(on ? color(s) : .clear, lineWidth: 2))
                    .contentShape(.rect)
                }
                .buttonStyle(.plain).help(on ? "Show all strategies" : "Show only \(s.name)")
                .accessibilityLabel("\(s.name), \(percent(s.measures.annual)) a year, worst drop \(percent(s.measures.drop)). \(s.verdict.word).")
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }.fixedSize(horizontal: false, vertical: true)
    }

    private func about(_ s: Strategy) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(s.description).whole()
            HStack(alignment: .top, spacing: 24) {
                fact("What the test did last, \(day(s.now.decided))", s.now.reason)
                if let setting = s.windows.last?.setting, !setting.isEmpty { fact("Setting in use", setting) }
                if let promised = s.promised { fact("Return for risk", promisedText(promised, s.measures.risk)) }
            }
        }.textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(12).card()
    }

    private func fact(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title).font(.system(size: 11)).foregroundStyle(Theme.subtext)
            Text(text).whole()
        }
    }
}
