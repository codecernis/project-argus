import ArgusCore
import SwiftUI

/// Catppuccin Mocha, as before. The first five line colours were checked, every one against every other, for colour blindness on this background.
enum Theme {
    static func hex(_ h: UInt32) -> Color { Color(red: Double(h >> 16 & 255) / 255, green: Double(h >> 8 & 255) / 255, blue: Double(h & 255) / 255) }
    static let base = hex(0x1E1E2E), mantle = hex(0x181825), surface = hex(0x313244)
    static let subtext = hex(0xA6ADC8), text = hex(0xCDD6F4), yellow = hex(0xF9E2AF), accent = hex(0x338CED)
    static let lines = [0x0F8CB0, 0xD23F45, 0x4AB57C, 0xD28E05, 0x9887EF, 0xE76624, 0xE24D8B, 0x0AAC23].map { hex(UInt32($0)) }
    static let holdDash: [CGFloat] = [4, 3]
}

/// Stands in for @State, whose macro comes with Xcode and not with the Command Line Tools.
final class Box<Value>: ObservableObject {
    @Published var value: Value
    init(_ value: Value) { self.value = value }
}

extension View {
    func card() -> some View { background(Theme.mantle, in: .rect(cornerRadius: 10)) }
    /// Wraps instead of being cut off.
    func whole() -> some View { fixedSize(horizontal: false, vertical: true) }
}

struct Root: View {
    @ObservedObject var m: Model

    var body: some View {
        VStack(spacing: 12) {
            if let trouble = m.trouble { warning(trouble).padding(10).frame(maxWidth: .infinity, alignment: .leading).card() }
            switch m.page {
            case .search: SearchPage(m: m)
            case .testing: Testing(m: m)
            case .result: if let r = m.result { Detail(m: m, r: r) }
            }
        }
        .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.base).foregroundStyle(Theme.text).font(.system(size: 13))
    }
}

/// The first page: a joke, one large bar, and the last few tickers. Lists open under the bar, which stays put.
struct SearchPage: View {
    @ObservedObject var m: Model
    @FocusState private var typing: Bool

    var body: some View {
        GeometryReader { space in
            VStack(spacing: 14) {
                Text(m.greeting).font(.system(size: 27, weight: .medium)).multilineTextAlignment(.center).minimumScaleFactor(0.7)
                    .frame(height: max(100, space.size.height * 0.27), alignment: .bottom).padding(.bottom, 12)
                    .accessibilityAddTraits(.isHeader)
                bar
                if m.atRest { few } else { list }
                Spacer(minLength: 0)
            }.frame(maxWidth: 680).frame(maxWidth: .infinity)
        }.task {
            typing = true
            try? await Task.sleep(for: .milliseconds(80))      // coming back from a result, the first ask is too early to take
            typing = true
        }
    }

    private var bar: some View {
        VStack(spacing: 10) {
            TextField("", text: $m.words).textFieldStyle(.plain)
                // macOS's own hint is too faint to read here.
                .background(alignment: .leading) { if m.words.isEmpty { Text("Name a ticker").foregroundStyle(Theme.subtext).accessibilityHidden(true) } }
                .font(.system(size: 21)).padding(.horizontal, 6).padding(.top, 4)
                .focused($typing).onSubmit { m.enter() }
                .onKeyPress(.downArrow) { m.move(1); return .handled }
                .onKeyPress(.upArrow) { m.move(-1); return .handled }
                .accessibilityLabel("Search a name or ticker")
            HStack(spacing: 14) {
                menu("Exchange", m.menus.exchanges, m.exchange) { m.choose(exchange: $0) }
                menu("Type", m.menus.kinds, m.kind) { m.choose(kind: $0) }
                Spacer()
                if m.searching, !m.atRest { ProgressView().controlSize(.small).accessibilityLabel("Searching") }
                Button { m.enter(); typing = true } label: {
                    Image(systemName: "arrow.up").font(.system(size: 14, weight: .bold)).foregroundStyle(m.words.isEmpty ? Theme.subtext : Theme.mantle)
                        .frame(width: 30, height: 30).background(m.words.isEmpty ? Theme.surface : Theme.accent, in: .circle).contentShape(.circle)
                }.buttonStyle(.plain).help("Open the top match").accessibilityLabel("Open the marked match")
            }
        }
        .padding(14).background(Theme.mantle, in: .rect(cornerRadius: 20))
        .overlay(RoundedRectangle(cornerRadius: 20).stroke(typing ? Theme.accent : Theme.surface))
    }

    /// The last few tested, or a few to start with.
    private var few: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                ForEach(m.recent.isEmpty ? Array(m.found.prefix(4)) : m.recent.map { Found(ticker: $0.ticker, name: $0.name) }) { f in
                    Button { m.open(f) } label: { Text(f.ticker).lineLimit(1) }.buttonStyle(Chip()).help(f.name).accessibilityLabel("\(f.ticker), \(f.name)")
                }
                if !m.recent.isEmpty { Button("See all") { m.all = true }.buttonStyle(.plain).foregroundStyle(Theme.subtext).padding(.leading, 4).accessibilityLabel("See all tested tickers") }
            }
            if let trouble = m.searchTrouble { warning(trouble) }
        }
    }

    private var list: some View {
        VStack(spacing: 10) {
            ScrollViewReader { scroll in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if !m.shownTested.isEmpty {
                            title("Already tested")
                            ForEach(m.shownTested, id: \.ticker) { t in
                                HStack(spacing: 4) {
                                    row(Found(ticker: t.ticker, name: t.name), beatsText(t.beats), marked: false)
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
                                row(f, [m.isTested(f.ticker) ? "Tested" : "", f.kind, f.exchange].filter { !$0.isEmpty }.joined(separator: " · "), marked: i == m.marked && !m.words.isEmpty)
                            }
                        }
                    }.padding(8)
                }
                .card()
                .onChange(of: m.marked) { if m.listed.indices.contains(m.marked) { scroll.scrollTo(m.listed[m.marked].id) } }
            }
            if m.words.isEmpty, m.all {
                HStack(alignment: .firstTextBaseline) {
                    if let tally = m.index.flatMap({ tallyText($0.tally) }) { Text(tally).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole() }
                    Spacer()
                    Button("Close") { m.all = false }.keyboardShortcut(.cancelAction).accessibilityLabel("Close the list")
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
        Text(text).font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.subtext).padding(.horizontal, 10).padding(.top, 8).accessibilityAddTraits(.isHeader)
    }

    private func menu(_ name: String, _ all: [String], _ now: String, _ pick: @escaping @MainActor @Sendable (String) -> Void) -> some View {
        Picker(name, selection: Binding(get: { now }, set: pick)) { ForEach(all, id: \.self) { Text($0) } }
            .labelsHidden().pickerStyle(.menu).buttonStyle(.borderless).fixedSize().accessibilityLabel(name)
    }

    private func row(_ f: Found, _ right: String, marked: Bool) -> some View {
        Button { m.open(f) } label: {
            HStack(spacing: 12) {
                Text(f.ticker).fontWeight(.semibold).lineLimit(1).frame(width: 100, alignment: .leading)
                Text(f.name).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                Text(right).font(.system(size: 12)).foregroundStyle(Theme.subtext).lineLimit(1)
            }.padding(.horizontal, 10).padding(.vertical, 7).contentShape(.rect)
        }
        .buttonStyle(Row(marked: marked))
        .accessibilityLabel("\(f.ticker), \(f.name), \(right)")
    }
}

/// Lights up under the pointer.
struct Row: ButtonStyle {
    let marked: Bool
    @StateObject private var over = Box(false)
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .background(marked || over.value || configuration.isPressed ? Theme.surface : .clear, in: .rect(cornerRadius: 7))
            .onHover { over.value = $0 }
    }
}

struct Chip: ButtonStyle {
    @StateObject private var over = Box(false)
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.padding(.horizontal, 14).padding(.vertical, 7)
            .background(over.value || configuration.isPressed ? Theme.surface : .clear, in: .capsule)
            .overlay(Capsule().stroke(Theme.surface)).contentShape(.capsule).onHover { over.value = $0 }
    }
}

struct Testing: View {
    @ObservedObject var m: Model
    var body: some View {
        VStack(spacing: 12) {
            ProgressView()
            // Read aloud, it would talk over the progress.
            Text(m.quip).font(.system(size: 24, weight: .medium)).multilineTextAlignment(.center).whole().accessibilityHidden(true)
            Text(m.testing.name == m.testing.ticker ? m.testing.ticker : "\(m.testing.ticker), \(m.testing.name)")
            Text(m.line).foregroundStyle(Theme.subtext).multilineTextAlignment(.center).whole()
            Button("Stop") { m.stop() }.keyboardShortcut(.cancelAction).accessibilityLabel("Stop the test")
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
        .task { while !Task.isCancelled { m.joke(); try? await Task.sleep(for: .milliseconds(1800)) } }
    }
}

func warning(_ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
        Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.yellow).accessibilityLabel("Warning")
        Text(text).whole().textSelection(.enabled)
    }
}
