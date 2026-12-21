import ArgusCore
import SwiftUI

struct Root: View {
    @ObservedObject var m: Model
    var body: some View {
        VStack(spacing: 12) {
            header
            if !m.notes.isEmpty { notices }
            if m.file == nil { empty } else {
                filters
                switch m.page {
                case .catalogue: Catalogue(m: m)
                case .compare: Compare(m: m)
                }
            }
        }
        .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.base).foregroundStyle(Theme.text).font(.system(size: 13))
    }

    private var header: some View {
        HStack(spacing: 14) {
            Text("Argus").font(.system(size: 17, weight: .semibold))
            Picker("Page", selection: $m.page) { Text("Strategies").tag(Page.catalogue); Text("Compare").tag(Page.compare) }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
            Spacer(minLength: 8)
            if let through = m.assets.first(where: { $0.ticker == m.asset })?.through { Text("Prices to \(day(through))").foregroundStyle(Theme.subtext) }
            if let working = m.working {
                if let share = m.share { ProgressView(value: share).frame(width: 90) } else { ProgressView().controlSize(.small) }
                Text(working).foregroundStyle(Theme.subtext)
                Button("Stop") { m.stopEngine() }
            } else {
                Button("Refresh now") { m.refresh() }
            }
        }.lineLimit(1)
    }

    private var notices: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Theme.yellow).accessibilityLabel("Warning")
            VStack(alignment: .leading, spacing: 3) {
                ForEach(m.notes.prefix(3), id: \.self) { Text($0).lineLimit(2).textSelection(.enabled) }
                if m.notes.count > 3 { Text("and \(m.notes.count - 3) more, in the log").foregroundStyle(Theme.subtext) }
            }
            Spacer()
            if m.hasLog { Button("Show log") { m.showLog() } }
        }.padding(12).card()
    }

    private var empty: some View {
        VStack(spacing: 10) {
            if m.working != nil {
                Text("Getting Argus ready").font(.system(size: 20, weight: .semibold))
                Text("The first time, it downloads every price and tests every strategy. That takes about a minute.").foregroundStyle(Theme.subtext)
            } else {
                Text("Nothing to show yet").font(.system(size: 20, weight: .semibold))
                Text("Argus needs prices before it can test anything.").foregroundStyle(Theme.subtext)
                Button("Get prices") { m.refresh() }
            }
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var filters: some View {
        HStack(spacing: 14) {
            Picker("Rank by", selection: $m.rank) { ForEach(Rank.allCases, id: \.self) { Text($0.rawValue) } }.pickerStyle(.segmented).fixedSize()
            Spacer(minLength: 8)
            Picker("Asset", selection: $m.asset) { ForEach(m.assets, id: \.ticker) { Text("\($0.ticker) · \($0.name)").tag($0.ticker) } }.labelsHidden().fixedSize()
            Picker("Period", selection: $m.span) { ForEach(Span.allCases, id: \.self) { Text($0.rawValue) } }.labelsHidden().fixedSize()
        }
    }
}

extension Model {
    /// What the charts draw: dollars, or how far below the last high.
    func curve(_ balance: [Double]) -> [Double] { rank == .drop ? drops(balance, from: a) : growth(balance, from: a) }
    func label(_ v: Double) -> String { rank == .drop ? percent(v) : dollars(v) }
}

struct Catalogue: View {
    @ObservedObject var m: Model
    var body: some View {
        let hold = m.holding, all = m.strategies.map { ($0, m.sums($0.id)) }.sorted { m.rank.value($0.1) > m.rank.value($1.1) }
        let hc = m.curve(m.file!.hold)
        ScrollView {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 320), spacing: 12)], spacing: 12) {
                ForEach(all, id: \.0.id) { s, sums in entry(s, sums, hold, hc) }
            }
        }
        HStack {
            Text(m.picks.full ? "Four ticked, which is the most you can compare." : "Tick up to four to compare.").foregroundStyle(Theme.subtext)
            Spacer()
            Button("Compare \(m.picks.ids.count) ticked") { m.page = .compare }.keyboardShortcut(.defaultAction)
        }
    }

    private func entry(_ s: StrategyInfo, _ sums: Sums, _ hold: Sums, _ hc: [Double]) -> some View {
        let style = Theme.style(s.id, in: m.strategies), e = m.entry(s.id), on = m.picks.ids.contains(s.id)
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("No. \(s.number) · \(s.kind)").foregroundStyle(Theme.subtext)
                Spacer()
                Toggle("Compare", isOn: Binding(get: { on }, set: { _ in m.picks.toggle(s.id) })).toggleStyle(.checkbox).disabled(!on && m.picks.full)
            }
            Text(s.name).font(.system(size: 17, weight: .semibold))
            Text(s.description).foregroundStyle(Theme.subtext).lineLimit(3, reservesSpace: true)
            if let e {
                LineChart(lines: [Line(y: hc, color: Theme.subtext, width: 1, dash: Theme.holdDash, opacity: 0.8), Line(y: m.curve(e.balance), color: style.color, width: 2, dash: [], opacity: 1)],
                          a: m.a, t: m.t, last: m.last, money: m.rank != .drop).frame(height: 90)
                HStack(alignment: .top) {
                    ForEach(Rank.allCases, id: \.self) { r in
                        VStack(alignment: .leading, spacing: 1) {
                            Text(r.text(sums)).font(.system(size: 16, weight: r == m.rank ? .bold : .regular)).monospacedDigit()
                            Text(r.rawValue).font(.system(size: 11)).foregroundStyle(Theme.subtext)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                HStack {
                    Text(s.id == "buy_and_hold" ? "What the rest have to beat" : (m.rank.value(sums) > m.rank.value(hold) ? "Better" : "No better") + " than just holding (\(m.rank.text(hold)))")
                    Spacer()
                    Button("Open") { m.open(s.id) }
                }.font(.system(size: 12)).foregroundStyle(Theme.subtext)
            } else {
                Text(m.file?.failed[s.id].map { "It failed on this asset: \($0)" } ?? "Not tested yet. Refresh now to test it.").foregroundStyle(Theme.yellow)
                Spacer(minLength: 0)
            }
        }.padding(14).card(on: on)
    }
}
