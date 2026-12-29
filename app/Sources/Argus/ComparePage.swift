import ArgusCore
import SwiftUI

/// Where the Add button is, so its card can open under it. Not a popover, which pictures can't draw.
private struct AddSpot: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? { nil }
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) { value = value ?? nextValue() }
}

/// Two to eight tickers side by side. The names stay put, the page scrolls under them, and the strategies open beside it.
struct ComparePage: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let window: CGSize

    private let fade = 12.0
    private var inside: Double { window.width - Space.edge * 2 }
    /// Only an answer with a grid has strategies to show.
    private var panel: Bool { c.panel && c.reply?.grid != nil || c.mixShown }
    /// A mix is judged by its line on the chart, so it stays beside the page even if the table has to give up its columns.
    private var beside: Bool { panel && (c.mixShown ? panelBeside(inside) : compareBeside(inside, c.picks.count)) }
    private var content: Double { pageWidth(inside, panel: beside) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            // Above what scrolls, so Stop is always in reach.
            if let t = c.testing { testing(t).frame(maxWidth: content).frame(maxWidth: .infinity).padding(.top, 4) }
            ZStack(alignment: .topTrailing) {
                HStack(alignment: .top, spacing: Space.cards) {
                    page.disabled(panel && !beside).accessibilityHidden(panel && !beside)
                        .transaction(value: panel) { if !glides { $0.animation = nil } }
                    if beside, let r = c.reply {
                        Group {
                            if c.mixShown { MixPanel(m: m, c: c, r: r).padding(.top, fade).padding(.bottom, -Space.cards) }
                            else { turning { scrolling { ComparePanel(m: m, c: c, r: r, width: panelWidth(inside)) } } }
                        }.frame(width: panelWidth(inside)).transition(slide)
                    }
                }.frame(maxWidth: .infinity)
                if panel, !beside { over }
            }
        }
        .animation(Motion.glide, value: panel)
        .overlayPreferenceValue(AddSpot.self) { spot in
            GeometryReader { space in if c.adding, let spot { adder(under: space[spot], in: space.size) } }
        }
        .saveCard(m.watching, c)
    }

    private var glides: Bool { twoColumns(pageWidth(inside, panel: true)) == twoColumns(pageWidth(inside, panel: false)) }
    private func turning(_ content: () -> some View) -> some View {
        ZStack { content().id(c.strategy ?? "").transition(Motion.push(from: c.strategy == nil ? -70 : 70)) }.animation(Motion.glide, value: c.strategy)
    }
    private var slide: AnyTransition { Motion.reduced ? .opacity : .offset(x: 60).combined(with: .opacity) }

    /// Where there's no room beside the page, the panel goes over it, as on a ticker's page.
    @ViewBuilder private var over: some View {
        Theme.base.opacity(0.6).contentShape(.rect).onTapGesture { (c.panel, c.strategy, c.mixing) = (false, nil, false) }
            .padding(.horizontal, -Space.edge).padding(.bottom, -Space.cards).accessibilityHidden(true).transition(.opacity).zIndex(1)
        if let r = c.reply {
            Group {
                if c.mixShown { MixPanel(m: m, c: c, r: r).padding([.top, .horizontal], Space.figures) }
                else { turning { ScrollView { ComparePanel(m: m, c: c, r: r, width: panelWidth(inside) - Space.figures * 2).padding(Space.figures) } } }
            }
                .clipShape(.rect(cornerRadius: 14))
                // The shadow is the background's alone. On the whole panel it turns the sliders' knobs grey.
                .background { RoundedRectangle(cornerRadius: 14).fill(Theme.base).shadow(color: .black.opacity(0.45), radius: 24, y: 8) }.overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.surface))
                .frame(width: panelWidth(inside)).padding(.top, fade).transition(slide).zIndex(2)      // or it closes behind the page's cards
        }
    }

    private func scrolling(@ViewBuilder _ content: () -> some View) -> some View {
        let out = beside ? Space.cards / 2 : Space.edge
        return ScrollView { content().padding(.horizontal, out).padding(.top, fade).padding(.bottom, Space.edge) }
            .mask { VStack(spacing: 0) { LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom).frame(height: fade); Rectangle() } }
            .padding(.horizontal, -out).padding(.bottom, -Space.cards)
    }

    // MARK: The names

    private var header: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { title; chips; add; Spacer(minLength: 8); save; strategies; mix }
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) { title; Spacer(minLength: 8); save; strategies; mix }
                Chips { chips; add }
            }
            // Narrower still, Save joins the names.
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) { title; Spacer(minLength: 8); strategies; mix }
                Chips { chips; add; save }
            }
        }
        .frame(maxWidth: content + (beside ? Space.cards + panelWidth(inside) : 0)).frame(maxWidth: .infinity)
    }

    private var save: some View { SavePill(w: m.watching, c: c) }

    @ViewBuilder private var title: some View {
        Button { m.back() } label: { Image(systemName: "chevron.left").font(.system(size: 13, weight: .semibold)).frame(width: 30, height: 30).background(Theme.surface, in: .circle).contentShape(.circle) }
            .buttonStyle(PressStyle()).help("Back").accessibilityLabel("Back")
            .background(Button("") { m.escape() }.keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true))
        Text("Compare").serif(28).lineLimit(1).fixedSize().accessibilityAddTraits(.isHeader)
    }

    @ViewBuilder private var chips: some View {
        ForEach(c.picks) { p in
            HStack(spacing: 0) {
                Button { m.open(compared: p) } label: {
                    HStack(spacing: 6) {
                        Circle().fill(p.color).frame(width: 8, height: 8)
                        Text(p.ticker).font(.system(size: 13, weight: .semibold)).lineLimit(1).fixedSize()
                    }.padding(.leading, 11).padding(.trailing, 4).frame(height: 30).contentShape(.rect)
                }.buttonStyle(PressStyle()).disabled(c.waits(p.ticker)).help(c.waits(p.ticker) ? "Its page opens once it's tested" : "Open \(p.name)").accessibilityLabel("\(p.ticker), \(p.name). \(c.waits(p.ticker) ? "Waiting to be tested" : "Open its page")")
                Button { c.remove(p.ticker) } label: { Image(systemName: "xmark").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext).frame(width: 28, height: 30).contentShape(.rect) }
                    .buttonStyle(PressStyle()).help("Take \(p.ticker) out").accessibilityLabel("Remove \(p.ticker) from the comparison")
            }
            .background(p.color.opacity(0.18), in: .capsule).overlay(RoundedRectangle(cornerRadius: 14.9, style: .circular).strokeBorder(p.color))
        }
    }

    @ViewBuilder private var add: some View {
        if c.picks.count < Comparing.most {
            Button { if c.adding { c.close() } else { c.open() } } label: { Label("Add", systemImage: "plus") }.buttonStyle(Pill())
                .help("Add a ticker").accessibilityLabel("Add a ticker").anchorPreference(key: AddSpot.self, value: .bounds) { $0 }
        } else {
            Text("Eight at most").font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1).fixedSize().frame(height: 28)
        }
    }

    @ViewBuilder private var strategies: some View {
        if c.reply?.grid != nil {
            Button { (c.panel, c.strategy) = (!c.panel, nil) } label: { Label("Strategies", systemImage: c.panel ? "xmark" : "sidebar.right") }.buttonStyle(Pill())
                .help(c.panel ? "Close the strategies" : "Show the strategies").accessibilityLabel(c.panel ? "Close the strategies" : "Show the strategies")
        }
    }

    @ViewBuilder private var mix: some View {
        if c.canMix {
            let help = c.mixing ? "Close the mix" : "Split money between them and see what it would have done"
            Button { c.toggleMix() } label: { Label("Mix", systemImage: c.mixing ? "xmark" : "chart.pie") }.buttonStyle(Pill())
                .help(help).accessibilityLabel(c.mixing ? "Close the mix" : "Mix").accessibilityValue(c.mixing ? "Open" : "Closed")
        }
    }

    private func adder(under button: CGRect, in size: CGSize) -> some View {
        let width = min(340, size.width)
        return ZStack(alignment: .topLeading) {
            Color.clear.contentShape(.rect).onTapGesture { c.close() }.accessibilityHidden(true)
            AddCard(c: c).frame(width: width).offset(x: max(0, min(button.minX, size.width - width)), y: button.maxY + 6)
        }.frame(width: size.width, height: size.height, alignment: .topLeading).transition(Motion.arrive(from: -6))
    }

    // MARK: The page

    private var page: some View {
        scrolling {
            VStack(alignment: .leading, spacing: Space.cards) {
                said
                if let trouble = c.trouble {
                    failed(trouble)
                    // The range or the currency may be what's wrong, so both can still be changed.
                    // A ranking goes by neither, so it says how to get back to them.
                    if CompareView(c.picks.count) == .rank { quiet(CompareView.rank.left!) } else { Chips { menu; ranging(c) } }
                }
                if c.picks.count < 2 {
                    plainly(c.picks.isEmpty ? "Add a ticker to compare." : "Add another to compare it with.", "Up to eight, side by side.")
                } else if let r = c.reply {
                    VStack(alignment: .leading, spacing: Space.cards) {
                        if let left = CompareView(r.tickers.count).left { quiet(left) }
                        if r.rank != nil { CompareRank(m: m, c: c, r: r, width: content - Space.inside * 2) } else {
                            money(r)
                            CompareChart(c: c, r: r, height: chartHeight(window: window.height), width: content - Space.inside * 2)
                            CompareTable(m: m, c: c, r: r, width: content - Space.inside * 2)
                            if r.pairs != nil { ComparePairs(m: m, c: c, r: r) }
                        }
                        quiet(r.rank != nil ? "Past results, not advice." : "Past prices, not advice. Adjusted for splits and dividends. Equal height is equal % gain.\(r.grid == nil ? "" : " Company figures are Yahoo's, unchecked.")")
                    }
                    // The old answer stays while a new one is on its way.
                    .opacity(c.loading || c.testing != nil ? 0.55 : 1).animation(Motion.fade, value: c.loading)
                } else if c.loading {
                    VStack(spacing: 12) { ProgressView().controlSize(.small); quiet("Working it out") }.frame(maxWidth: .infinity).padding(.vertical, 48)
                }
            }.frame(width: content).frame(maxWidth: .infinity)
        }.frame(width: beside ? content : nil)
    }

    /// What has to be read before the figures: who was left out, and what's wrong with any of them.
    @ViewBuilder private var said: some View {
        let shown = c.reply?.tickers.filter { c.has($0.ticker) } ?? []
        let old = shown.filter { age(through: $0.through, today: today).old }.map(\.ticker)
        let warned = c.leftOut + shown.flatMap { t in
            (old.contains(t.ticker) ? ["\(t.ticker)'s prices stop on \(day(t.through))."] : [])
                + placed(t.notes).top.map { brief($0, on: t.ticker) }
        }
        if !warned.isEmpty { VStack(alignment: .leading, spacing: 4) { ForEach(warned, id: \.self) { warning($0).font(.system(size: 12)) } } }
        if c.testing == nil, !c.dropped.isEmpty || !old.isEmpty {
            Chips {
                if !c.dropped.isEmpty {
                    Button { c.retry() } label: { Label("Try \(c.dropped.count == 1 ? c.dropped[0].ticker : "them") again", systemImage: "arrow.clockwise") }
                        .buttonStyle(Pill()).help("Put \(c.dropped.map(\.ticker).joined(separator: ", ")) back and test again").accessibilityLabel("Try \(c.dropped.map(\.ticker).joined(separator: ", ")) again")
                }
                if !old.isEmpty {
                    Button { c.renew(old) } label: { Label(old.count == 1 ? "Test \(old[0]) again" : "Test these \(old.count) again", systemImage: "arrow.clockwise") }
                        .buttonStyle(Pill()).disabled(c.loading).help("Get newer prices for \(old.joined(separator: ", ")). About a minute each at most").accessibilityLabel("Test \(old.joined(separator: ", ")) again for newer prices")
                }
            }
        }
    }

    /// "Compare in" and the rates used, with the engine's notes on them.
    private func money(_ r: Compared) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 14) { menu; rates(r) }
                VStack(alignment: .leading, spacing: 8) { menu; rates(r) }
            }
            ForEach(r.notes, id: \.self) { note in
                if r.converted { quiet(note) } else { warning(note).font(.system(size: 12)) }
            }
        }
    }

    private func rates(_ r: Compared) -> some View {
        VStack(alignment: .leading, spacing: 2) { ForEach(r.rates, id: \.currency) { quiet($0.said(in: r.currency)) } }.textSelection(.enabled)
    }

    private var menu: some View {
        HStack(spacing: 8) {
            Text("Compare in").foregroundStyle(Theme.subtext).lineLimit(1).fixedSize().accessibilityHidden(true)
            Menu {
                Picker("Compare in", selection: Binding(get: { c.currency }, set: { c.use(currency: $0) })) { ForEach(Comparing.currencies, id: \.self) { Text($0) } }.pickerStyle(.inline).labelsHidden()
            } label: {
                HStack(spacing: 6) { Text(c.currency); Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)) }
            }.menuStyle(.button).menuIndicator(.hidden).buttonStyle(Pill()).fixedSize().accessibilityLabel("Compare in").accessibilityValue(c.currency)
        }
    }

    private func plainly(_ title: String, _ short: String) -> some View {
        VStack(spacing: 6) { Text(title).serif(17).multilineTextAlignment(.center).whole(); quiet(short) }
            .frame(maxWidth: .infinity).padding(.vertical, 40).padding(.horizontal, Space.inside).card(14)
    }

    private func failed(_ why: String) -> some View {
        VStack(alignment: .leading, spacing: Space.figures) {
            warning(why)
            Button { c.ask() } label: { Label("Try again", systemImage: "arrow.clockwise") }.buttonStyle(Pill())
        }.padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14)
    }

    private func testing(_ t: Comparing.Running) -> some View {
        VStack(spacing: 10) {
            Text("Testing \(t.ticker) (\(t.at) of \(t.of))").serif(17).multilineTextAlignment(.center).whole()
            if let (done, all) = progress(t.line) {
                Capsule().fill(Theme.surface).frame(width: 240, height: 4)
                    .overlay(alignment: .leading) { Capsule().fill(Theme.accent).frame(width: 240 * CGFloat(done) / CGFloat(all)) }
                    .animation(Motion.glide, value: done).frame(height: 16).accessibilityElement().accessibilityLabel("Progress").accessibilityValue("\(done) of \(all) done")
            } else { ProgressView().controlSize(.small).frame(height: 16) }
            Text(t.line).font(.system(size: 12)).foregroundStyle(Theme.subtext).multilineTextAlignment(.center).whole()
            Button { c.stop() } label: { Label("Stop", systemImage: "stop.fill") }.buttonStyle(Pill()).accessibilityLabel("Stop testing")
        }.padding(Space.inside).frame(maxWidth: .infinity).card(14)
    }
}

/// A search box and a list: tested tickers first, then whatever the search finds.
private struct AddCard: View {
    @ObservedObject var c: Comparing
    @FocusState private var typing: Bool

    var body: some View {
        let all = c.choices
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.subtext).accessibilityHidden(true)
                TextField("", text: $c.words).textFieldStyle(.plain).focused($typing)
                    .background(alignment: .leading) { if c.words.isEmpty { Text("Name a ticker").foregroundStyle(Theme.subtext).accessibilityHidden(true) } }
                    .onSubmit { c.enter() }
                    .onKeyPress(.downArrow) { c.move(1); return .handled }
                    .onKeyPress(.upArrow) { c.move(-1); return .handled }
                    .onKeyPress(.escape) { c.close(); return .handled }
                    .accessibilityLabel("Search a ticker to add")
                if c.searching { ProgressView().controlSize(.small).accessibilityLabel("Searching") }
            }
            .padding(.horizontal, 12).frame(height: 38).background(Theme.base, in: .rect(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(typing ? Theme.accent : Theme.surface, lineWidth: 1.5))
            if let trouble = c.searchTrouble { warning(trouble).font(.system(size: 12)).padding(.horizontal, 4) }
            if all.isEmpty {
                if !c.searching { quiet(c.words.isEmpty ? "Type a name or ticker." : "Nothing found. Try another name or ticker.").padding(.horizontal, 4).padding(.bottom, 4) }
            } else {
                ScrollViewReader { scroll in
                    ScrollView {
                        VStack(spacing: 2) { ForEach(Array(all.enumerated()), id: \.element.id) { i, f in row(f, marked: i == c.marked) } }
                    }
                    .frame(height: min(CGFloat(all.count) * 46, 276))
                    .onChange(of: c.marked) { if all.indices.contains(c.marked) { scroll.scrollTo(all[c.marked].id) } }
                }
            }
        }
        .padding(10).background(Theme.mantle, in: .rect(cornerRadius: 14)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.raised)).shadow(color: .black.opacity(0.45), radius: 24, y: 8)
        .task { typing = true }
    }

    private func row(_ f: Found, marked: Bool) -> some View {
        Button { c.add(f) } label: {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(f.ticker).fontWeight(.semibold).lineLimit(1)
                    Text(f.name).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(1)
                }.frame(maxWidth: .infinity, alignment: .leading)
                Text(c.isTested(f.ticker) ? "Tested" : f.exchange).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(1)
            }.padding(.horizontal, 10).frame(height: 44).contentShape(.rect)
        }
        .buttonStyle(Row(marked: marked))
        .accessibilityLabel("Add \(f.ticker), \(f.name)\(c.isTested(f.ticker) ? ", tested" : "")").id(f.id)
    }
}

private func ranging(_ c: Comparing) -> some View {
    Choices(all: Comparing.ranges.map { ($0, $0) }, now: c.range, label: { ["YTD": "This year so far", "1Y": "One year", "5Y": "Five years"][$0] ?? "All the history they share" }) { c.show(range: $0) }
}

/// Every ticker's worth from 100, on one chart.
private struct CompareChart: View {
    @ObservedObject var c: Comparing
    let r: Compared, height, width: Double

    var body: some View {
        let own = r.tickers.filter { c.has($0.ticker) && $0.line?.count == r.dates.count }
        // With the mix open, every line comes from its answer: its own days, all from 100 there.
        let mix = c.mixDrawn
        let dates = mix?.dates ?? r.dates
        let shown: [(ticker: String, line: [Double])] = mix.map { m in m.tickers.filter { c.has($0.ticker) && $0.line.count == m.dates.count }.map { ($0.ticker, $0.line) } } ?? own.map { ($0.ticker, $0.line ?? []) }
        let mixLine = mix.flatMap { $0.line.count == dates.count ? $0.line : nil }
        let from = mix?.from ?? r.from, to = mix?.to ?? r.to
        let start = "All start at 100, \(mix?.converted ?? r.converted ? "in \(mix?.currency ?? r.currency)" : "each in its own currency")"
        let ends = (shown.map { "\($0.ticker) ends at \(index($0.line.last ?? 0))" } + (mixLine.map { ["Mix, dashed, ends at \(index($0.last ?? 0))"] } ?? [])).joined(separator: ", ")
        let ink = Theme.text.opacity(c.mixFresh ? 1 : 0.35)
        let choices = ranging(c)
        let span = quiet("\(day(from)) to \(day(to))")
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { choices; Text(start).font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1).fixedSize(); Spacer(minLength: 8); span.fixedSize() }
                VStack(alignment: .leading, spacing: 8) { choices; quiet("\(start). \(day(from)) to \(day(to)).") }
            }
            // More than a few days short of the chart's own start.
            if let mix, mix.note != nil || (daysBetween(r.from, mix.from) ?? 0) > 7 { quiet("The mix starts \(day(mix.from)), so every line starts there.") }
            LineChart(lines: shown.map { Line(name: $0.ticker, color: c.color($0.ticker), values: $0.line, width: 1.75) } + (mixLine.map { [Line(name: "Mix", color: ink, values: $0, width: 2, dash: [6, 4])] } ?? []),
                      dates: dates, fit: shown.map(\.line) + (mixLine.map { [$0] } ?? []), say: index, tagged: true, snug: true, pointed: c.pointed)
                .frame(height: height).zIndex(1)      // or the names underneath are drawn over its label
                .accessibilityElement().accessibilityLabel("Chart. \(start), from \(day(from)) to \(day(to)). \(ends).")
                .id(r.range + r.currency).transition(.opacity)
            // Too narrow for a tag at the end of each line, so they're named underneath.
            if width < 600 {
                Chips {
                    ForEach(shown, id: \.ticker) { t in
                        HStack(spacing: 6) {
                            Capsule().fill(c.color(t.ticker)).frame(width: 14, height: 3)
                            Text("\(t.ticker) \(index(t.line.last ?? 0))").font(.system(size: 12)).monospacedDigit().lineLimit(1).fixedSize()
                        }.padding(.trailing, 8)
                    }
                    if let mixLine {
                        HStack(spacing: 6) {
                            HStack(spacing: 2) { ForEach(0..<3, id: \.self) { _ in Capsule().fill(ink).frame(width: 4, height: 3) } }
                            Text("Mix \(index(mixLine.last ?? 0))").font(.system(size: 12)).monospacedDigit().lineLimit(1).fixedSize()
                        }.padding(.trailing, 8)
                    }
                }.accessibilityHidden(true)
            }
        }
        .animation(Motion.fade, value: r.range + r.currency)
        .padding(Space.inside).card(14).zIndex(1)     // its label can hang below it
    }

    private func index(_ v: Double) -> String { v.formatted(.number.precision(.fractionLength(0)).locale(Locale(identifier: "en_US"))) }
}

/// A ticker's colour and name, so colour is never the only sign.
struct Named: View {
    let ticker: String, color: Color
    var size: CGFloat = 13
    var body: some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(ticker).font(.system(size: size, weight: .semibold)).lineLimit(1).minimumScaleFactor(0.85)
        }
    }
}

/// The ticker page's figures, side by side. Too narrow for columns, each row becomes a small block.
private struct CompareTable: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let r: Compared, width: Double

    private let gap = 12.0

    var body: some View {
        let shown = r.tickers.indices.filter { c.has(r.tickers[$0].ticker) }
        let (label, column, blocks) = compareColumns(width, shown.count)
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Which one suits you?").serif(17, .semibold).whole().accessibilityAddTraits(.isHeader)
                quiet("Bold is the best in its row, not advice.")
            }
            if blocks {
                VStack(alignment: .leading, spacing: 6) { ForEach(shown, id: \.self) { i in HStack(alignment: .firstTextBaseline, spacing: gap) { called(i, size: 12).frame(width: 90, alignment: .leading); quiet(r.tickers[i].name) } } }
            } else {
                HStack(alignment: .top, spacing: gap) {
                    Color.clear.frame(width: label, height: 1)
                    ForEach(shown, id: \.self) { i in
                        VStack(alignment: .leading, spacing: 2) { called(i); Text(r.tickers[i].name).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(2).multilineTextAlignment(.leading) }.frame(width: column, alignment: .leading)
                    }
                }
            }
            ForEach(r.grid == nil && r.tickers.count > 4 ? r.scanned : r.rows, id: \.name) { row in
                let key = "help/compare-\(row.name)"
                Divider().overlay(Theme.surface)
                VStack(alignment: .leading, spacing: 8) {
                    if blocks {
                        name(row, key: key)
                        ForEach(shown, id: \.self) { i in
                            HStack(alignment: .firstTextBaseline, spacing: gap) {
                                Named(ticker: r.tickers[i].ticker, color: c.color(r.tickers[i].ticker), size: 12).frame(width: 90, alignment: .leading).accessibilityHidden(true)
                                cell(row, i).frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                    } else {
                        HStack(alignment: .top, spacing: gap) {
                            name(row, key: key).frame(width: label, alignment: .leading)
                            ForEach(shown, id: \.self) { i in cell(row, i, narrow: column < 165).frame(width: column, alignment: .leading) }
                        }
                    }
                    if m.open[key] ?? false { answer(row.help).textSelection(.enabled) }
                }
            }
            let differ = r.differences
            if !differ.isEmpty {
                Divider().overlay(Theme.surface)
                ForEach(differ, id: \.self) { quiet($0).textSelection(.enabled) }
            }
        }
        .padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14)
    }

    private func called(_ i: Int, size: CGFloat = 13) -> some View { Named(ticker: r.tickers[i].ticker, color: c.color(r.tickers[i].ticker), size: size) }

    private func name(_ row: CompareRow, key: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .top, spacing: 2) {
                Text(row.name).font(.system(size: 12, weight: .medium)).whole().padding(.top, 2)
                Spacer(minLength: 0)
                ask(key, row.name)
            }
            if let aside = row.aside { Text(aside).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole() }
        }
    }

    /// A price in two currencies goes on two lines before it's ever cut short, and every one of them does, or none.
    private func cell(_ row: CompareRow, _ i: Int, narrow: Bool = false) -> some View {
        let text = row.texts[i], best = row.best == i, parts = text.components(separatedBy: " | ")
        let missing = ["Not known", "Doesn't apply", "Not a useful number here"].contains(text)
        let written = { (s: String) in Text(s).font(.system(size: missing ? 12 : 14, weight: best ? .bold : .regular)).foregroundStyle(missing ? Theme.subtext : Theme.text).monospacedDigit() }
        return VStack(alignment: .leading, spacing: 2) {
            if parts.count > 1, narrow { ForEach(parts, id: \.self) { written($0).lineLimit(1).minimumScaleFactor(0.8) } }
            else { written(text).whole() }
            if let note = row.notes[i] { Text(note).font(.system(size: 11)).foregroundStyle(Theme.subtext).monospacedDigit().whole() }
        }
        .textSelection(.enabled)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel([r.tickers[i].ticker, row.spoken, parts.joined(separator: ", "), row.notes[i], best ? "best in this row" : nil].compactMap(\.self).joined(separator: ", "))
    }
}

/// Whether owning two of them spreads much.
private struct ComparePairs: Explains {
    @ObservedObject var m: Model
    @ObservedObject var c: Comparing
    let r: Compared

    var body: some View {
        let all = (r.pairs?.all ?? []).filter { c.has($0.a) && c.has($0.b) }, from = r.pairs?.from ?? r.from
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Do they move together?").serif(17, .semibold).whole().accessibilityAddTraits(.isHeader)
                explained("compare-together", "Week by week, since \(day(from)).", [
                    "Two that move together rise and fall in the same weeks, so owning both spreads your money less than it seems.",
                    "The number runs from −1 to 1. Near 1 they move as one, near 0 one says little about the other, and below 0 they tend to go opposite ways.",
                    "Things that rarely move together can still fall together in a crash.",
                    "It's counted by the week\(r.converted ? ", in \(r.currency)" : ""), because markets close at different hours.",
                    "It goes by up to five years, from \(day(from)), whatever range the chart shows.",
                ])
            }
            ForEach(Array(all.enumerated()), id: \.offset) { _, p in
                Divider().overlay(Theme.surface)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) { names(p); Spacer(minLength: 12); verdict(p) }
                    VStack(alignment: .leading, spacing: 4) { names(p); verdict(p) }
                }
                .accessibilityElement(children: .ignore).accessibilityLabel(["\(p.a) and \(p.b)", p.word, p.number].compactMap(\.self).joined(separator: ", "))
            }
        }
        .padding(Space.inside).frame(maxWidth: .infinity, alignment: .leading).card(14)
    }

    private func names(_ p: Compared.Pair) -> some View {
        HStack(spacing: 6) {
            Named(ticker: p.a, color: c.color(p.a))
            Text("and").foregroundStyle(Theme.subtext)
            Named(ticker: p.b, color: c.color(p.b))
        }.lineLimit(1).fixedSize()
    }

    private func verdict(_ p: Compared.Pair) -> some View {
        HStack(spacing: 12) {
            if let number = p.number {
                Text(p.word).lineLimit(1).fixedSize()
                Text(number).fontWeight(.semibold).monospacedDigit().frame(width: 40, alignment: .trailing)
            } else { quiet(p.word) }
        }
    }
}
