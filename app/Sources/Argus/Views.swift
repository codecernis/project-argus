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

/// The first page: exchange on the left, words in the middle, type on the right.
struct SearchPage: View {
    @ObservedObject var m: Model
    @FocusState private var typing: Bool

    var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 10) {
                menu("Exchange", m.menus.exchanges, m.exchange) { m.choose(exchange: $0) }
                TextField("", text: $m.words).textFieldStyle(.plain)
                    // macOS's own hint is too faint to read here.
                    .background(alignment: .leading) { if m.words.isEmpty { Text("Search a name or ticker").foregroundStyle(Theme.subtext).accessibilityHidden(true) } }
                    .font(.system(size: 17)).padding(.horizontal, 12).padding(.vertical, 9)
                    .background(Theme.mantle, in: .rect(cornerRadius: 9))
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(typing ? Theme.accent : Theme.surface))
                    .overlay(alignment: .trailing) { if m.searching { ProgressView().controlSize(.small).padding(.trailing, 10).accessibilityLabel("Searching") } }
                    .focused($typing).onSubmit { m.enter() }
                    .onKeyPress(.downArrow) { m.move(1); return .handled }
                    .onKeyPress(.upArrow) { m.move(-1); return .handled }
                    .accessibilityLabel("Search a name or ticker")
                menu("Type", m.menus.kinds, m.kind) { m.choose(kind: $0) }
            }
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
                        if let trouble = m.searchTrouble { warning(trouble).padding(10) }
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
            if let tally = m.index.flatMap({ tallyText($0.tally) }) { Text(tally).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole() }
        }.onAppear { typing = true }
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
            .labelsHidden().pickerStyle(.menu).controlSize(.large).frame(width: 150).accessibilityLabel(name)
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

struct Testing: View {
    @ObservedObject var m: Model
    var body: some View {
        VStack(spacing: 12) {
            ProgressView()
            Text("Testing \(m.testing.ticker)").font(.system(size: 20, weight: .semibold))
            if m.testing.name != m.testing.ticker { Text(m.testing.name).foregroundStyle(Theme.subtext) }
            Text(m.line).foregroundStyle(Theme.subtext).multilineTextAlignment(.center).whole()
            Button("Stop") { m.stop() }.keyboardShortcut(.cancelAction).accessibilityLabel("Stop the test")
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

func warning(_ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
        Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.yellow).accessibilityLabel("Warning")
        Text(text).whole().textSelection(.enabled)
    }
}
