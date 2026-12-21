import ArgusCore
import SwiftUI

struct Compare: View {
    @ObservedObject var m: Model
    private struct Shown { let info: StrategyInfo, sums: Sums, curve: [Double], color: Color, dash: [CGFloat] }

    var body: some View {
        let hold = m.holding, hc = m.curve(m.file!.hold)
        let shown = m.compared.compactMap { s in
            m.entry(s.id).map { e in
                let style = Theme.style(s.id, in: m.strategies)
                return Shown(info: s, sums: m.sums(s.id), curve: m.curve(e.balance), color: style.color, dash: style.dash)
            }
        }
        let best = shown.max { m.rank.value($0.sums) < m.rank.value($1.sums) }?.info.id
        combined(shown, best, hold, hc)
        HStack(alignment: .top, spacing: 12) {
            Detail(m: m, hold: hold).frame(maxWidth: .infinity)
            Grid(horizontalSpacing: 12, verticalSpacing: 12) {
                ForEach([0, 2], id: \.self) { row in
                    GridRow { ForEach([row, row + 1], id: \.self) { i in slot(i, shown, best, hc) } }
                }
            }.frame(maxWidth: .infinity)
        }
        clock
    }

    private func combined(_ shown: [Shown], _ best: String?, _ hold: Sums, _ hc: [Double]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                if let top = shown.first(where: { $0.info.id == best }) {
                    Text("Best: \(top.info.name), \(m.rank.text(top.sums))").font(.system(size: 15, weight: .semibold))
                    if m.rank.value(hold) > m.rank.value(top.sums) + 1e-9 {
                        Text(shown.count == 1 ? "But just holding did better" : "But just holding beat them all").foregroundStyle(Theme.yellow)
                    }
                } else { Text("Just holding").font(.system(size: 15, weight: .semibold)) }
                Spacer()
                Text(m.rank == .drop ? "How far below its last high" : "Growth of $10,000, each step up is the same % gain").foregroundStyle(Theme.subtext)
            }
            HStack(spacing: 18) {
                ForEach(shown, id: \.info.id) { s in
                    HStack(spacing: 6) {
                        LineKey(color: s.color, dash: s.dash)
                        Text("\(s.info.name) \(m.rank.text(s.sums))").fontWeight(s.info.id == best ? .semibold : .regular).foregroundStyle(s.info.id == best ? Theme.text : Theme.subtext)
                    }
                }
                HStack(spacing: 6) { LineKey(color: Theme.subtext, dash: Theme.holdDash); Text("Just holding \(m.rank.text(hold))").foregroundStyle(Theme.subtext) }
            }.lineLimit(1).minimumScaleFactor(0.7)
            LineChart(lines: lines(shown, best, hc), a: m.a, t: m.t, last: m.last, money: m.rank != .drop, dates: m.file!.dates, hover: m.hover)
                .overlay {
                    GeometryReader { geo in
                        Color.clear.contentShape(.rect).onContinuousHover { phase in
                            if case .active(let p) = phase {
                                let w = geo.size.width - LineChart.left - LineChart.right
                                m.hover = min(m.t - m.a, max(0, Int(((p.x - LineChart.left) / w * CGFloat(m.last - m.a)).rounded())))
                            } else { m.hover = nil }
                        }
                    }
                }
            Text(readout(shown, hc)).font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1).minimumScaleFactor(0.8)
        }.padding(14).card().frame(height: 280)
    }

    private func lines(_ shown: [Shown], _ best: String?, _ hc: [Double]) -> [Line] {
        var out = [Line(y: hc, color: Theme.subtext, width: 1.5, dash: Theme.holdDash, opacity: 1)]
        for s in shown where s.info.id != best { out.append(Line(y: s.curve, color: s.color, width: 1.5, dash: s.dash, opacity: 0.85)) }
        for s in shown where s.info.id == best { out.append(Line(y: s.curve, color: s.color, width: 3, dash: s.dash, opacity: 1)) }
        return out
    }

    private func readout(_ shown: [Shown], _ hc: [Double]) -> String {
        guard let h = m.hover, h <= m.t - m.a, hc.indices.contains(h) else { return "Hover the chart to compare any day." }
        var parts = [day(m.file!.dates[m.a + h]) + ":"]
        for s in shown { parts.append("\(s.info.name) \(m.label(s.curve[h]))") }
        parts.append("Just holding \(m.label(hc[h]))")
        return parts.joined(separator: "   ")
    }

    @ViewBuilder private func slot(_ i: Int, _ shown: [Shown], _ best: String?, _ hc: [Double]) -> some View {
        let picks = m.compared
        if i < picks.count { quarter(picks[i], shown.first { $0.info.id == picks[i].id }, picks[i].id == best && shown.count > 1, hc) } else {
            Menu("Add a strategy") {
                ForEach(m.strategies.filter { !m.picks.ids.contains($0.id) }) { s in Button(s.name) { m.picks.toggle(s.id); m.selected = s.id } }
            }.menuStyle(.button).fixedSize().frame(maxWidth: .infinity, maxHeight: .infinity)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.surface, style: .init(lineWidth: 1, dash: [6, 4])))
        }
    }

    private func quarter(_ info: StrategyInfo, _ s: Shown?, _ best: Bool, _ hc: [Double]) -> some View {
        Button { m.selected = info.id } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text(info.name).fontWeight(.semibold).lineLimit(1)
                    if best { Image(systemName: "trophy.fill").foregroundStyle(Theme.yellow).accessibilityLabel("Best") }
                    Spacer(minLength: 24)
                }
                if let s {
                    LineChart(lines: [Line(y: hc, color: Theme.subtext, width: 1, dash: Theme.holdDash, opacity: 0.8), Line(y: s.curve, color: s.color, width: 2, dash: [], opacity: 1)],
                              a: m.a, t: m.t, last: m.last, money: m.rank != .drop)
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(m.rank.text(s.sums)).font(.system(size: 20, weight: .semibold)).monospacedDigit().fixedSize()
                        Text(m.rank.rawValue.lowercased()).foregroundStyle(Theme.subtext)
                    }.lineLimit(1)
                    Text("\(Int((s.sums.invested * 100).rounded()))% invested on average").font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1)
                } else {
                    Text(m.file?.failed[info.id] == nil ? "Not tested yet. Refresh now to test it." : "It failed on this asset.").foregroundStyle(Theme.yellow)
                    Spacer()
                }
            }.padding(12).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).contentShape(.rect)
        }.buttonStyle(.plain).card(on: m.selected == info.id)
            .overlay(alignment: .topTrailing) {
                Button { m.picks.toggle(info.id) } label: { Image(systemName: "xmark").font(.system(size: 10, weight: .bold)).foregroundStyle(Theme.subtext).padding(12).contentShape(.rect) }
                    .buttonStyle(.plain).accessibilityLabel("Remove \(info.name)")
            }
    }

    private var clock: some View {
        HStack(spacing: 12) {
            Button { m.toggle() } label: { Image(systemName: m.playing ? "pause.fill" : "play.fill").frame(width: 18) }
                .keyboardShortcut(.space, modifiers: []).accessibilityLabel(m.playing ? "Pause" : "Play")
            Slider(value: Binding(get: { Double(m.t) }, set: { m.pause(); m.t = Int($0) }), in: Double(m.firstDay)...Double(max(m.last, m.firstDay + 1))).accessibilityLabel("Date")
            Text(day(m.file!.dates[m.t])).monospacedDigit().frame(width: 90, alignment: .trailing)
            Picker("Speed", selection: $m.speed) { Text("1×").tag(1); Text("3×").tag(3); Text("10×").tag(10) }.pickerStyle(.segmented).labelsHidden().fixedSize()
        }
    }
}

struct Detail: View {
    @ObservedObject var m: Model
    let hold: Sums
    var body: some View {
        ScrollView {
            if let info = m.strategies.first(where: { $0.id == m.selected }) {
                if let e = m.entry(info.id) { about(info, e) } else {
                    VStack(alignment: .leading, spacing: 10) {
                        title(info)
                        Text(m.file?.failed[info.id].map { "It failed on this asset: \($0)" } ?? "Not tested yet. Refresh now to test it.").foregroundStyle(Theme.yellow)
                    }.padding(16).frame(maxWidth: .infinity, alignment: .leading)
                }
            } else { Text("Add a strategy to read about it here.").foregroundStyle(Theme.subtext).padding(16).frame(maxWidth: .infinity, alignment: .leading) }
        }
        .mask { VStack(spacing: 0) { Color.black; LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom).frame(height: 28) } }      // there's more below
        .card()
    }

    private func title(_ s: StrategyInfo) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("No. \(s.number) · \(s.kind)").foregroundStyle(Theme.subtext)
            Text(s.name).font(.system(size: 20, weight: .semibold))
        }
    }

    private func about(_ s: StrategyInfo, _ e: Entry) -> some View {
        let f = m.file!, st = m.sums(s.id), end = m.t == m.last
        return VStack(alignment: .leading, spacing: 12) {
            title(s)
            Text(s.description).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
            VStack(alignment: .leading, spacing: 3) {
                Text(end ? "Its latest decision, at the close on \(day(e.latest.decided))" : "On this day").font(.system(size: 12)).foregroundStyle(Theme.subtext)
                Text(end ? explain(e.latest.reason, held: e.latest.position) : explain(e.reasons[e.reason[min(m.t, e.reason.count - 1)]], held: e.held[m.t])).fixedSize(horizontal: false, vertical: true)
            }.padding(10).frame(maxWidth: .infinity, alignment: .leading).background(Theme.surface, in: .rect(cornerRadius: 8))
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 7) {
                GridRow { Text("").frame(maxWidth: .infinity, alignment: .leading).gridColumnAlignment(.leading); Text("This"); Text("Just holding") }.foregroundStyle(Theme.subtext)
                row("Return for risk", Rank.risk.text(st), Rank.risk.text(hold), m.rank == .risk)
                row("Money made", percent(st.money), percent(hold.money), m.rank == .money)
                row("Per year", String(format: "%+.1f%%", st.annual * 100), String(format: "%+.1f%%", hold.annual * 100), false)
                row("Worst drop", percent(st.drop), percent(hold.drop), m.rank == .drop)
                row("Invested on average", "\(Int((st.invested * 100).rounded()))%", "100%", false)
                row("Trades", st.trades.formatted(), "1", false)
            }.monospacedDigit()
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 12) {
                    Text("Price, the year up to this day").foregroundStyle(Theme.subtext)
                    Spacer()
                    Text("▲ buy")
                    Text("▼ sell").foregroundStyle(Theme.subtext)
                }.font(.system(size: 12))
                TradeChart(price: f.price, held: e.held, from: max(m.a, m.t - f.days), to: m.t, color: Theme.style(s.id, in: m.strategies).color).frame(height: 120)
            }
            Divider().overlay(Theme.surface)
            Text("Could it be luck?").fontWeight(.semibold)
            Text(luckText(e.luck, tried: m.strategies.count, assets: m.assets.count)).foregroundStyle(Theme.subtext).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
            Divider().overlay(Theme.surface)
            Text("Strong in, weak in").fontWeight(.semibold)
            Text("Average gain or loss per quarter, compared with just holding").font(.system(size: 12)).foregroundStyle(Theme.subtext)
            Grid(alignment: .trailing, horizontalSpacing: 16, verticalSpacing: 7) {
                ForEach(moods(e.balance, hold: f.hold, from: m.a, to: m.t, days: f.days), id: \.name) { q in
                    GridRow {
                        Text(q.name).frame(maxWidth: .infinity, alignment: .leading).gridColumnAlignment(.leading)
                        Text(q.quarters == 0 ? "none yet" : String(format: "%+.1f points", q.gap * 100)).monospacedDigit()
                        Text(q.quarters == 1 ? "1 quarter" : "\(q.quarters) quarters").foregroundStyle(Theme.subtext)
                    }
                }
            }
            Text("Trading costs are guesses, and money in cash earns nothing.").font(.system(size: 12)).foregroundStyle(Theme.subtext)
        }.padding(16).padding(.bottom, 14)
    }

    private func row(_ a: String, _ b: String, _ c: String, _ on: Bool) -> some View {
        GridRow { Text(a).frame(maxWidth: .infinity, alignment: .leading); Text(b); Text(c) }.fontWeight(on ? .semibold : .regular)
    }
}
