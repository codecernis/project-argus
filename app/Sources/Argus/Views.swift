import ArgusCore
import SwiftUI

/// Catppuccin Mocha, as before. The first five line colours were checked, every one against every other, for colour blindness on this background.
enum Theme {
    static func hex(_ h: UInt32) -> Color { Color(red: Double(h >> 16 & 255) / 255, green: Double(h >> 8 & 255) / 255, blue: Double(h & 255) / 255) }
    static let base = hex(0x1E1E2E), mantle = hex(0x181825), surface = hex(0x313244)
    static let subtext = hex(0xA6ADC8), text = hex(0xCDD6F4), yellow = hex(0xF9E2AF), accent = hex(0x338CED)
    /// What a figure is compared with, and a button under the pointer.
    static let lavender = hex(0xB4BEFE)
    static let grey = hex(0x7F849C), raised = hex(0x45475A)
    static let good = hex(0xA6E3A1), bad = hex(0xF38BA8)
    static let lines = [0x0F8CB0, 0xD23F45, 0x4AB57C, 0xD28E05, 0x9887EF, 0xE76624, 0xE24D8B, 0x6F5CF0, 0xD9D53A].map { hex(UInt32($0)) }
    static let holdDash: [CGFloat] = [4, 3]
    /// Where just holding came to, on a bar.
    static let mark = StrokeStyle(lineWidth: 1.5, dash: [2, 1.5])
}

/// Stands in for @State, whose macro comes with Xcode and not with the Command Line Tools.
final class Box<Value>: ObservableObject {
    @Published var value: Value
    init(_ value: Value) { self.value = value }
}

extension View {
    /// Wraps instead of being cut off.
    func whole() -> some View { fixedSize(horizontal: false, vertical: true) }
}

struct Root: View {
    @ObservedObject var m: Model

    var body: some View {
        GeometryReader { space in VStack(spacing: Space.figures) {
            if let trouble = m.trouble { warning(trouble).padding(12).frame(maxWidth: .infinity, alignment: .leading).card() }
            switch m.page {
            case .search: SearchPage(m: m, w: m.watching).modifier(Arrive())
            case .testing: Testing(m: m).modifier(Arrive())
            case .result: if let r = m.result { Detail(m: m, r: r, window: .init(width: space.size.width, height: space.size.height + space.safeAreaInsets.top)).modifier(Arrive()) }
            case .compare: ComparePage(m: m, c: m.comparing, window: .init(width: space.size.width, height: space.size.height + space.safeAreaInsets.top)).modifier(Arrive())
            }
        }
        .padding(.horizontal, Space.edge).padding(.top, 12).padding(.bottom, Space.cards).frame(maxWidth: .infinity, maxHeight: .infinity) }
        // The window has no title of its own, so the name sits in the bar, level with the traffic lights.
        .overlay(alignment: .top) { Text("Argus").serif(13).foregroundStyle(Theme.subtext).frame(height: 28).ignoresSafeArea().allowsHitTesting(false).accessibilityHidden(true) }
        .background(Theme.base).foregroundStyle(Theme.text).font(.system(size: 13))
    }
}

/// The first page: a joke, one large bar, and the last few tickers. Lists open under the bar, which stays put.
struct SearchPage: View {
    @ObservedObject var m: Model
    @ObservedObject var w: Watching
    @FocusState private var typing: Bool

    var body: some View {
        GeometryReader { space in
            VStack(spacing: Space.figures) {
                Text(m.greeting).serif(32).multilineTextAlignment(.center).minimumScaleFactor(0.7)
                    // Lower in a short window once there are watchlists to fit under the tickers.
                    .frame(height: w.lists.isEmpty && w.notice == nil ? max(96, space.size.height * 0.25) : max(48, min(space.size.height * 0.25, space.size.height - (w.notice == nil ? 500 : 560))), alignment: .bottom).padding(.bottom, 16)
                    .accessibilityAddTraits(.isHeader)
                bar
                if m.atRest { few(narrow: space.size.width < 480) } else { list }
                Spacer(minLength: 0)
            }.frame(maxWidth: 760).frame(maxWidth: .infinity)
        }
        .onChange(of: w.lists.isEmpty) { if w.lists.isEmpty { typing = true } }      // the last one was deleted
        .task {
            typing = true
            try? await Task.sleep(for: .milliseconds(80))      // coming back from a result, the first ask is too early to take
            typing = true
        }
    }

    private var bar: some View {
        VStack(spacing: 14) {
            TextField("", text: $m.words).textFieldStyle(.plain)
                // macOS's own hint is too faint to read here.
                .background(alignment: .leading) { if m.words.isEmpty { Text("Name a ticker").foregroundStyle(Theme.subtext).accessibilityHidden(true) } }
                .font(.system(size: 21)).padding(.horizontal, 6).padding(.top, 4)
                .focused($typing).onSubmit { m.enter() }
                .onKeyPress(.downArrow) { m.move(1); return .handled }
                .onKeyPress(.upArrow) { m.move(-1); return .handled }
                .accessibilityLabel("Search a name or ticker")
            HStack(spacing: 8) {
                menu("Exchange", "building.columns", m.menus.exchanges, m.exchange) { m.choose(exchange: $0) }
                menu("Type", "square.grid.2x2", m.menus.kinds, m.kind) { m.choose(kind: $0) }
                Spacer()
                if m.searching, !m.atRest { ProgressView().controlSize(.small).accessibilityLabel("Searching") }
                Button { m.enter(); typing = true } label: {
                    Image(systemName: "arrow.up").font(.system(size: 14, weight: .bold)).foregroundStyle(m.words.isEmpty ? Theme.subtext : Theme.mantle)
                        .frame(width: 30, height: 30).background(m.words.isEmpty ? Theme.surface : Theme.accent, in: .circle).contentShape(.circle)
                }.buttonStyle(PressStyle()).help("Open the top match").accessibilityLabel("Open the marked match")
            }
        }
        .padding(Space.figures).background(Theme.mantle, in: .rect(cornerRadius: 20))
        .overlay(RoundedRectangle(cornerRadius: 20).strokeBorder(typing ? Theme.accent : Theme.surface, lineWidth: 1.5)).animation(Motion.fade, value: typing)
    }

    /// The last few tested, or a few to start with.
    private func few(narrow: Bool) -> some View {
        // Four across don't fit a window squeezed this far, so they go two by two.
        let row = narrow ? AnyLayout(Pairs()) : AnyLayout(HStackLayout(spacing: Space.inside))
        return VStack(spacing: Space.cards) {
            row {
                ForEach(m.recent.isEmpty ? Array(m.found.prefix(4)) : m.recent.map { Found(ticker: $0.ticker, name: $0.name) }) { f in
                    Tile(ticker: f.ticker, name: f.name, glance: m.glances[f.ticker]) { m.open(f) }
                }
            }.padding(.top, 12)
            if !m.recent.isEmpty { Button { m.all = true } label: { Label("See all", systemImage: "list.bullet") }.buttonStyle(Pill()).accessibilityLabel("See all tested tickers") }
            WatchTiles(m: m, w: w, narrow: narrow)
            if let trouble = m.searchTrouble { warning(trouble) }
        }
    }

    private var list: some View {
        VStack(spacing: Space.figures) {
            ScrollViewReader { scroll in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if !m.shownTested.isEmpty {
                            title("Already tested")
                            ForEach(m.shownTested, id: \.ticker) { t in
                                HStack(spacing: 4) {
                                    row(Found(ticker: t.ticker, name: t.name), beatsText(t.beats), "clock", marked: false)
                                    Button { m.remove(t.ticker) } label: { Image(systemName: "xmark").foregroundStyle(Theme.subtext).padding(7).contentShape(.rect) }
                                        .buttonStyle(.plain).help("Remove \(t.ticker)").accessibilityLabel("Remove \(t.ticker)")
                                }.id("tested " + t.ticker)      // or a removed row turns up again below, looking tested
                            }
                        }
                        if m.words.isEmpty, m.all { if m.tested.isEmpty { Text("Nothing tested yet.").foregroundStyle(Theme.subtext).padding(10) } }
                        else if let trouble = m.searchTrouble { warning(trouble).padding(10) }
                        else if m.found.isEmpty, !m.searching { Text(nothing).foregroundStyle(Theme.subtext).padding(10) }
                        else if !m.listed.isEmpty {
                            title(m.words.isEmpty ? heading : "Matches")
                            ForEach(Array(m.listed.enumerated()), id: \.element.id) { i, f in
                                row(f, [m.isTested(f.ticker) ? "Tested" : "", f.kind, f.exchange].filter { !$0.isEmpty }.joined(separator: " · "), symbol(kind: f.kind), marked: i == m.marked && !m.words.isEmpty)
                            }
                        }
                    }.padding(12)
                }
                .card()
                .onChange(of: m.marked) { if m.listed.indices.contains(m.marked) { scroll.scrollTo(m.listed[m.marked].id) } }
            }
            if m.words.isEmpty, m.all {
                HStack(alignment: .firstTextBaseline) {
                    if let tally = m.index.flatMap({ tallyText($0.tally) }) { Text(tally).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }
                    Spacer()
                    Button { m.all = false } label: { Label("Close", systemImage: "xmark") }.buttonStyle(Pill()).keyboardShortcut(.cancelAction).accessibilityLabel("Close the list")
                }
            }
        }
    }

    private var nothing: String {
        let place = m.exchange == m.menus.exchanges[0] ? "" : " on \(m.exchange)", type = m.kind == m.menus.kinds[0] ? "" : " under \(m.kind)"
        return "Nothing found\(place)\(type). Try another name\(place + type == "" ? "" : ", exchange or type")."
    }

    private var heading: String {
        if m.exchange != m.menus.exchanges[0] { return m.kind == "Funds" ? "Funds on \(m.exchange)" : "Biggest on \(m.exchange)" }
        return m.kind == m.menus.kinds[0] ? "Some to start with" : m.menus.unlisted.contains(m.kind) ? m.kind : "Biggest in the US"
    }

    private func title(_ text: String) -> some View {
        Text(text).font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.subtext).padding(.horizontal, 12).padding(.top, 10).padding(.bottom, 4).accessibilityAddTraits(.isHeader)
    }

    private func menu(_ name: String, _ symbol: String, _ all: [String], _ now: String, _ pick: @escaping @MainActor @Sendable (String) -> Void) -> some View {
        Menu {
            Picker(name, selection: Binding(get: { now }, set: pick)) { ForEach(all, id: \.self) { Text($0) } }.pickerStyle(.inline).labelsHidden()
        } label: {
            HStack(spacing: 6) { Image(systemName: symbol); Text(now); Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold)) }
        }.menuStyle(.button).menuIndicator(.hidden).buttonStyle(Pill()).fixedSize().accessibilityLabel(name).accessibilityValue(now)
    }

    private func row(_ f: Found, _ right: String, _ symbol: String, marked: Bool) -> some View {
        Button { m.open(f) } label: {
            HStack(spacing: 12) {
                Image(systemName: symbol).foregroundStyle(Theme.subtext).frame(width: 20).accessibilityHidden(true)
                Text(f.ticker).fontWeight(.semibold).lineLimit(1).frame(width: 100, alignment: .leading)
                Text(f.name).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                Text(right).font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1)
            }.padding(.horizontal, 12).padding(.vertical, 10).contentShape(.rect)
        }
        .buttonStyle(Row(marked: marked))
        .accessibilityLabel("\(f.ticker), \(f.name), \(right)")
    }
}

/// Two to a row, each half as wide.
private struct Pairs: Layout {
    private let gap = Space.figures, height = 156.0
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let rows = Double((subviews.count + 1) / 2)
        return CGSize(width: proposal.width ?? 340, height: max(0, rows * (height + gap) - gap))
    }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let width = (bounds.width - gap) / 2
        for (i, view) in subviews.enumerated() {
            view.place(at: CGPoint(x: bounds.minX + Double(i % 2) * (width + gap), y: bounds.minY + Double(i / 2) * (height + gap)), proposal: ProposedViewSize(width: width, height: height))
        }
    }
}

/// Lights up under the pointer.
struct Row: ButtonStyle {
    let marked: Bool
    @StateObject private var over = Box(false)
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(marked || configuration.isPressed ? Theme.surface : over.value ? Theme.surface.opacity(0.5) : .clear, in: .rect(cornerRadius: 8))
            .animation(Motion.fade, value: over.value)
            .onHover { over.value = $0 }
    }
}

/// A tested ticker as a cover: its last year as a line, and what it closed at.
struct Tile: View {
    let ticker, name: String
    let glance: Glance?
    let open: () -> Void
    @StateObject private var over = Box(false)

    private var old: Bool { glance.map { age(through: $0.through, today: today).old } ?? false }
    /// An old price says so, in place of a year that isn't the last one.
    private var change: String? { glance.map { old ? "on \(day($0.through))" : "\(percent($0.change)) in 1Y" } }
    private var price: String? { glance.map { priceText($0.close.last ?? 0, kind: $0.kind, currency: $0.currency) } }

    private func foot(_ size: CGFloat, _ change: String?) -> some View {
        HStack(spacing: 6) {
            Text(price ?? " ").font(.system(size: size, weight: .semibold)).fixedSize()
            Spacer(minLength: 0)
            if let change { Text(change).font(.system(size: min(size, 12))).foregroundStyle(Theme.subtext).fixedSize() }
        }.monospacedDigit().lineLimit(1)
    }

    var body: some View {
        Button(action: open) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text(ticker).font(.system(size: 14, weight: .semibold)).lineLimit(1)
                    Spacer(minLength: 0)
                    if let glance { Image(systemName: symbol(kind: glance.kind)).font(.system(size: 12)).foregroundStyle(Theme.subtext) }
                }
                Text(name).font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1)
                if let glance { Spark(values: glance.close) } else { Color.clear }
                // A price is never cut short. A long one is set smaller, and at worst stands alone.
                ViewThatFits(in: .horizontal) { foot(12, change); foot(10, change); foot(12, nil) }
            }
            .padding(Space.figures).frame(maxWidth: 220).frame(height: 156).card(14).contentShape(.rect(cornerRadius: 14))
        }
        .buttonStyle(PressStyle())
        .scaleEffect(over.value && !Motion.reduced ? 1.03 : 1)
        .shadow(color: .black.opacity(over.value ? 0.35 : 0), radius: 10, y: 5)
        .animation(Motion.snap, value: over.value).onHover { over.value = $0 }
        .help(name).accessibilityLabel(["\(ticker), \(name)", price, old ? change : glance.map { "\(percent($0.change)) in a year" }].compactMap(\.self).joined(separator: ", "))
    }
}

/// A page comes in softly. The one before it is gone at once, so its keys can't still be listening.
private struct Arrive: ViewModifier {
    @StateObject private var here = Box(false)
    func body(content: Content) -> some View {
        content.opacity(here.value ? 1 : 0).offset(y: here.value || Motion.reduced ? 0 : 10)
            .onAppear { withAnimation(Motion.settle) { here.value = true } }
    }
}

struct Testing: View {
    @ObservedObject var m: Model
    var body: some View {
        VStack(spacing: Space.figures) {
            // Read aloud, it would talk over the progress.
            ZStack { Text(m.quip).serif(28).multilineTextAlignment(.center).whole().accessibilityHidden(true).id(m.quip).transition(.opacity) }.animation(Motion.glide, value: m.quip)
            Text(m.testing.name == m.testing.ticker ? m.testing.ticker : "\(m.testing.ticker), \(m.testing.name)")
            bar.padding(.top, 8)
            Text(m.line).foregroundStyle(Theme.subtext).multilineTextAlignment(.center).whole()
            Button { m.stop() } label: { Label("Stop", systemImage: "stop.fill") }.buttonStyle(Pill()).padding(.top, 8).keyboardShortcut(.cancelAction).accessibilityLabel("Stop the test")
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
        .task { while !Task.isCancelled { m.joke(); try? await Task.sleep(for: .milliseconds(1800)) } }
    }

    /// What the engine has finished, once it says.
    @ViewBuilder private var bar: some View {
        if let (done, all) = progress(m.line) {
            Capsule().fill(Theme.surface).frame(width: 240, height: 4)
                .overlay(alignment: .leading) { Capsule().fill(Theme.accent).frame(width: 240 * CGFloat(done) / CGFloat(all)) }
                .animation(Motion.glide, value: done).frame(height: 16).accessibilityElement().accessibilityLabel("Progress").accessibilityValue("\(done) of \(all) done")
        } else { ProgressView().controlSize(.small).frame(height: 16) }
    }
}

func warning(_ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
        Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.yellow).accessibilityLabel("Warning")
        Text(text).whole().textSelection(.enabled)
    }
}
