import ArgusCore
import SwiftUI

private let own = ["breakout", "buy_the_dip", "momentum", "moving_average_cross", "steady_risk", "monthly_trend", "average_of_five", "winter_only", "turn_of_month"]
/// A strategy keeps its colour on every ticker. One you wrote yourself gets one by its name.
func color(_ s: Strategy) -> Color { Theme.lines[(own.firstIndex(of: s.id) ?? s.id.unicodeScalars.reduce(0) { $0 + Int($1.value) }) % Theme.lines.count] }

/// One ticker, on one page. Its name and price stay put, and the page scrolls under them. The strategies open beside it.
struct Detail: View {
    @ObservedObject var m: Model
    let r: TickerResult, window: CGSize

    private var range: Stretch { r.ranges[m.range] }
    private let fade = 12.0
    private var inside: Double { window.width - Space.edge * 2 }
    private var beside: Bool { m.panel && panelBeside(inside) }
    private var content: Double { m.full ? inside - (beside ? panelWidth(inside) + Space.cards : 0) : pageWidth(inside, panel: m.panel) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            ZStack(alignment: .topTrailing) {
                HStack(alignment: .top, spacing: Space.cards) {
                    page.disabled(m.panel && !beside).accessibilityHidden(m.panel && !beside)
                        .transaction(value: m.panel) { if !glides { $0.animation = nil } }
                    if beside { turning { scrolling { Panel(m: m, r: r) } }.frame(width: panelWidth(inside)).transition(slide) }
                }.frame(maxWidth: .infinity)
                if m.panel, !beside { over }
            }
        }.animation(Motion.glide, value: m.panel)
    }

    /// The page glides over if it keeps its columns. If two become one, its cards would fly across each other, so it's there at once.
    private var glides: Bool { twoColumns(pageWidth(inside, panel: true)) == twoColumns(pageWidth(inside, panel: false)) }
    /// The list and the strategy chosen from it push each other out of the way. Each starts at its top.
    private func turning(_ content: () -> some View) -> some View {
        ZStack { content().id(m.selected ?? "").transition(Motion.push(from: m.selected == nil ? -70 : 70)) }.animation(Motion.glide, value: m.selected)
    }

    private var slide: AnyTransition { Motion.reduced ? .opacity : .offset(x: 60).combined(with: .opacity) }

    /// Where there's no room beside the page, the panel goes over it. Clicking beside it closes it.
    @ViewBuilder private var over: some View {
        Theme.base.opacity(0.6).contentShape(.rect).onTapGesture { m.showStrategies() }
            .padding(.horizontal, -Space.edge).padding(.bottom, -Space.cards).accessibilityHidden(true).transition(.opacity)
        turning { ScrollView { Panel(m: m, r: r).padding(Space.figures) } }
            .background(Theme.base).clipShape(.rect(cornerRadius: 14)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.surface)).shadow(color: .black.opacity(0.45), radius: 24, y: 8)
            .frame(width: panelWidth(inside)).padding(.top, fade).transition(slide)
    }

    @ViewBuilder private var page: some View {
        if m.full {
            VStack(alignment: .leading, spacing: 8) { chart.zIndex(1); caption }.padding(.top, fade).frame(width: content)
        } else {
            scrolling {
                VStack(alignment: .leading, spacing: Space.cards) {
                    VStack(alignment: .leading, spacing: 8) { chart.frame(height: chartHeight(window: window.height)).zIndex(1); caption }.zIndex(1)     // its label can hang below it
                    Questions(m: m, r: r)
                }.frame(width: content).frame(maxWidth: .infinity)
            }.frame(width: beside ? content : nil)
        }
    }

    /// What scrolls away fades out under the header, and the scroll bar stands beside the cards, not on them.
    private func scrolling(@ViewBuilder _ content: () -> some View) -> some View {
        let out = beside ? Space.cards / 2 : Space.edge
        return ScrollView { content().padding(.horizontal, out).padding(.top, fade).padding(.bottom, Space.edge) }
            .mask { VStack(spacing: 0) { LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom).frame(height: fade); Rectangle() } }
            .padding(.horizontal, -out).padding(.bottom, -Space.cards)
    }

    private var caption: some View {
        Text("Past prices, not advice.\(["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) ? " Adjusted for splits and dividends." : "") Equal height is equal % gain.")
            .font(.system(size: 12)).foregroundStyle(Theme.subtext).whole()
    }

    private var header: some View {
        let age = age(through: r.through, today: today), date = age.old ? nil : age.text
        return VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { title; date.map { quiet($0).fixedSize() }; Spacer(minLength: 8); buttons }
                VStack(alignment: .leading, spacing: 8) { HStack(spacing: 12) { title; Spacer(minLength: 8); buttons }; date.map(quiet) }
                VStack(alignment: .leading, spacing: 12) { HStack(spacing: 12) { title; Spacer(minLength: 0) }; HStack(spacing: 12) { date.map(quiet).fixedSize(); Spacer(minLength: 0); buttons } }
                // Too many buttons to share a line with the date.
                VStack(alignment: .leading, spacing: 12) { HStack(spacing: 12) { title; Spacer(minLength: 0) }; date.map(quiet); HStack(spacing: 8) { buttons } }
            }
            let notes = (age.old ? [age.text] : []) + placed(r.notes).top
            if !notes.isEmpty { VStack(alignment: .leading, spacing: 4) { ForEach(notes, id: \.self) { warning($0).font(.system(size: 12)) } } }
        }.frame(maxWidth: m.full ? .infinity : content + (beside ? Space.cards + panelWidth(inside) : 0)).frame(maxWidth: .infinity)
    }

    @ViewBuilder private var title: some View {
        Button { m.back() } label: { Image(systemName: "chevron.left").font(.system(size: 13, weight: .semibold)).frame(width: 30, height: 30).background(Theme.surface, in: .circle).contentShape(.circle) }
            .buttonStyle(PressStyle()).help(m.fromCompare ? "Back to the comparison" : "Back to search").accessibilityLabel(m.fromCompare ? "Back to the comparison" : "Back to search")
            .background(Button("") { m.escape() }.keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true))
        Image(systemName: symbol(kind: r.kind)).font(.system(size: 17)).foregroundStyle(Theme.subtext).accessibilityHidden(true)
        Text(r.ticker).serif(28).lineLimit(1).fixedSize()
        Text(r.name).font(.system(size: 14)).foregroundStyle(Theme.subtext).lineLimit(1).help(r.name)
        Text(priceText(r.lately.close, r)).font(.system(size: 20, weight: .semibold)).monospacedDigit().fixedSize()
            .help("The last close, \(day(r.through))").accessibilityLabel("Last close \(priceText(r.lately.close, r))")
    }

    @ViewBuilder private var buttons: some View {
        if earlierDay(r.ran, now: .now) {
            Button { m.test(Found(ticker: r.ticker, name: r.name)) } label: { Label("Test again", systemImage: "arrow.clockwise") }.buttonStyle(Pill()).accessibilityLabel("Test \(r.ticker) again with the newest prices")
        }
        Button { m.compare() } label: { Label("Compare", systemImage: "square.split.2x1") }.buttonStyle(Pill())
            .help("Put \(r.ticker) beside others").accessibilityLabel("Compare \(r.ticker) with others")
        Button { m.showStrategies() } label: { Label("Strategies", systemImage: m.panel ? "xmark" : "sidebar.right") }.buttonStyle(Pill())
            .help(m.panel ? "Close the strategies" : "Show the strategies").accessibilityLabel(m.panel ? "Close the strategies" : "Show the strategies")
    }

    /// With the change over the range beside the dates, or on its own line where there's no room.
    private func controls(_ change: Text?) -> some View {
        let name = m.full ? "Smaller chart" : "Full chart"
        return HStack(spacing: 6) {
            Choices(all: Array(r.ranges.enumerated()).map { ($0.offset, $0.element.id) }, now: m.range, label: { ["YTD": "This year so far", "1Y": "One year", "5Y": "Five years"][$0] ?? "Its whole history" }) { m.range = $0 }
            change?.lineLimit(1).fixedSize().padding(.leading, 4)
            Spacer(minLength: 0)
            Button { m.full.toggle() } label: { Label(name, systemImage: m.full ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right") }.buttonStyle(Pill()).help(name).accessibilityLabel(name)
        }
    }

    private var chart: some View {
        let from = range.from, close = r.price.close, worth = { (s: Strategy) in line(s.balance, over: close, from: from) }
        let shown = m.drawn, price = Array(close[from...]), bright = m.bright, yours = m.selected == nil ? nil : shown.first.flatMap { s in m.yours(s).map { (s, line($0.balance, over: close, from: from)) } }
        let lines = [Line(name: r.ticker, color: Theme.text, values: price, width: 1.75, filled: shown.isEmpty)]
            + shown.map { Line(name: $0.name, color: color($0), values: worth($0), width: m.selected == nil ? 1.6 : 2.25, traced: bright.contains($0.id) ? m.selected ?? "all" : nil, id: $0.id, faint: !bright.contains($0.id)) }
            + (yours.map { [Line(name: "Yours", color: color($0.0), values: $0.1, width: 1.75, dash: [5, 3])] } ?? [])
        return VStack(alignment: .leading, spacing: 8) {
            let change = Text(changeText(range, since: r.price.dates[from], kind: r.kind)).font(.system(size: 12)).foregroundStyle(Theme.subtext)
            ViewThatFits(in: .horizontal) {
                controls(change)
                controls(change).labelStyle(.iconOnly)
                VStack(alignment: .leading, spacing: 8) { controls(nil); change.whole() }
                VStack(alignment: .leading, spacing: 8) { controls(nil).labelStyle(.iconOnly); change.whole() }
            }
            ZStack {
            LineChart(lines: lines, dates: Array(r.price.dates[from...]), fit: [price] + (m.panel ? r.strategies.map(worth) : []) + (yours.map { [$0.1] } ?? []), say: { priceText($0, r) }, tagged: !shown.isEmpty, pointed: m.pointed, marked: m.marks) { m.selected = $0 }
                .accessibilityElement().accessibilityLabel("Price chart, \(changeText(range, since: r.price.dates[from], kind: r.kind)). Ends at \(priceText(close.last!, r)). "
                    + shown.map { "\($0.name) ends at \(priceText(worth($0).last ?? 0, r))." }.joined(separator: " "))
                // A new range fades in. Its lines have other days on another scale, so there's nothing true to slide between.
                .id(m.range).transition(.opacity)
            }.animation(Motion.fade, value: m.range)
        }.padding(Space.inside).frame(maxHeight: .infinity).card(14)
    }
}
