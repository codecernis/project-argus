import ArgusCore
import SwiftUI

/// Beside the chart: the stock in plain questions, or the strategies.
struct Sidebar: View {
    @ObservedObject var m: Model
    let r: TickerResult
    /// Whether there's room to expand.
    let widens: Bool

    private static let days = { let f = DateFormatter(); f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = "yyyy-MM-dd"; return f }()
    private var today: String { Self.days.string(from: .now) }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Choices(all: Tab.allCases.map { ($0, $0 == .stock && r.kind != "EQUITY" ? "Overview" : $0.rawValue) }, now: m.tab) { m.tab = $0 }
                Spacer(minLength: 0)
                if widens { Button { m.wide.toggle() } label: { Label(m.wide ? "Shrink" : "Expand", systemImage: m.wide ? "chevron.right" : "chevron.left") }
                    .controlSize(.small).accessibilityLabel(m.wide ? "Shrink the sidebar" : "Expand the sidebar") }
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
            .onChange(of: m.selected) { _, now in if now != nil { withAnimation { to.scrollTo("about", anchor: .top) } } }
            }
        }.card()
    }

    private func quiet(_ text: String) -> some View { Text(text).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }

    // MARK: The stock

    @ViewBuilder private var stock: some View {
        VStack(alignment: .leading, spacing: 4) {
            quiet("How long might you hold it? This changes what comes first.")
            Choices(all: Horizon.allCases.map { ($0, $0.title) }, now: m.horizon) { m.horizon = $0 }
        }
        let all = questions(r, range: m.range, horizon: m.horizon, today: today)
        ForEach(Array(all.enumerated()), id: \.element.id) { i, q in chapter(q, first: i < 2) }
        quiet("Argus doesn't score this or tell you to buy." + (r.company.map { " Company figures come from Yahoo, as of \(day($0.date)), and haven't been checked against the company's own reports." } ?? ""))
        ForEach(placed(r.notes).foot, id: \.self) { quiet($0) }
    }

    private func chapter(_ q: Chapter, first: Bool) -> some View {
        let key = "\(m.horizon.rawValue)/\(q.id.rawValue)", on = m.open[key] ?? first
        return VStack(alignment: .leading, spacing: 12) {
            Button { m.open[key] = !on } label: {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(q.id.title).font(.system(size: 14, weight: .semibold))
                        quiet(q.short)
                    }
                    Spacer(minLength: 8)
                    Image(systemName: on ? "chevron.up" : "chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext)
                }.contentShape(.rect)
            }.buttonStyle(.plain).accessibilityLabel("\(q.id.title) \(q.short)").accessibilityValue(on ? "Open" : "Closed").accessibilityAddTraits(.isHeader)
            if on { ForEach(q.metrics, id: \.name) { metric($0) } }
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.surface))
    }

    private func metric(_ x: Metric) -> some View {
        let key = "help/\(x.name)", on = m.open[key] ?? false
        return VStack(alignment: .leading, spacing: 3) {
            quiet(x.name)
            Text(x.value).font(.system(size: 16, weight: .semibold)).monospacedDigit().whole()
            Text(x.sentence).whole()
            if let help = x.help {
                Button { m.open[key] = !on } label: {
                    Label("How to read this", systemImage: on ? "chevron.down" : "chevron.right").font(.system(size: 12)).foregroundStyle(Theme.subtext).padding(.vertical, 2).contentShape(.rect)
                }.buttonStyle(.plain).accessibilityLabel("How to read \(x.name)").accessibilityValue(on ? "Open" : "Closed")
                if on { Text(help).foregroundStyle(Theme.subtext).whole().padding(.leading, 12).overlay(alignment: .leading) { Rectangle().fill(Theme.surface).frame(width: 2) } }
            }
        }.textSelection(.enabled)
    }

    // MARK: Strategies

    @ViewBuilder private var strategies: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(truth(r)).fontWeight(.semibold).whole()
            quiet("A strategy is a fixed rule for when to hold it, and how much. Ranked by the least bumpy for what they made, not by money made.")
            quiet("Yearly returns are for the whole test, \(r.from.prefix(4)) to \(r.through.prefix(4)), not the chart's dates.")
        }
        ForEach(placed(r.notes).strategies, id: \.self) { warning($0).font(.system(size: 12)) }
        VStack(spacing: 2) {
            HStack {
                VStack(alignment: .leading, spacing: 1) { Text("Just holding").fontWeight(.semibold); quiet("The one to beat") }
                Spacer()
                VStack(alignment: .trailing, spacing: 1) { Text("\(percent(r.hold.measures.annual)) a year").fontWeight(.semibold); quiet("\(percent(r.hold.measures.drop)) at worst") }
            }.padding(10).overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.surface)).padding(.bottom, 4).accessibilityElement(children: .combine)
            ForEach(Array(ranked(r.strategies).enumerated()), id: \.element.id) { i, s in row(i + 1, s) }
        }
        if let s = r.strategies.first(where: { $0.id == m.selected }) { about(s).id("about") } else if !r.strategies.isEmpty { quiet("Choose one to see it alone and what it does.") }
        ForEach(r.failed.sorted { $0.key < $1.key }, id: \.key) { id, why in warning(failedLine(id, why)).font(.system(size: 12)) }
    }

    private func row(_ rank: Int, _ s: Strategy) -> some View {
        let on = s.id == m.selected
        return Button { m.pick(s.id) } label: {
            HStack(spacing: 9) {
                Text("\(rank)").foregroundStyle(Theme.subtext).monospacedDigit().frame(width: 14)
                Capsule().fill(color(s, in: r)).frame(width: 14, height: 3)
                Text(s.name).fontWeight(on ? .semibold : .regular)
                Spacer(minLength: 8)
                Text("\(percent(s.measures.annual)) a year").foregroundStyle(Theme.subtext).monospacedDigit()
            }.padding(.horizontal, 10).padding(.vertical, 8).contentShape(.rect)
        }.buttonStyle(Row(marked: on)).accessibilityLabel("Number \(rank), \(s.name), \(percent(s.measures.annual)) a year").accessibilityAddTraits(on ? .isSelected : [])
    }

    private func about(_ s: Strategy) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(s.name).font(.system(size: 14, weight: .semibold))
            Text(s.description).whole()
            LineChart(lines: [Line(name: "Just holding", color: Theme.subtext, values: r.hold.balance, width: 1, dash: Theme.holdDash), Line(name: s.name, color: color(s, in: r), values: s.balance, width: 1.5)],
                      dates: r.dates, fit: [r.hold.balance] + r.strategies.map(\.balance), bare: true).frame(height: 90).accessibilityHidden(true)
            quiet("The whole test. The dashed line is just holding.")
            fact("Against just holding", against(s, r.hold))
            fact("Worst drop", "\(percent(s.measures.drop)), against \(percent(r.hold.measures.drop)) for just holding.")
            fact("Could it be luck?", luckText(s.luck))
            fact("What the test did last, \(day(s.now.decided))", s.now.reason)
            if let setting = s.windows.last?.setting, !setting.isEmpty { fact("Setting in use", setting) }
        }.textSelection(.enabled).padding(12).frame(maxWidth: .infinity, alignment: .leading).overlay(RoundedRectangle(cornerRadius: 9).stroke(Theme.surface))
    }

    private func fact(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 1) { quiet(title); Text(text).whole() }
    }
}
