import ArgusCore
import SwiftUI

/// Catppuccin Mocha, as before. One accent for the picked strategy, grey dashes for holding.
enum Theme {
    static func hex(_ h: UInt32) -> Color { Color(red: Double(h >> 16 & 255) / 255, green: Double(h >> 8 & 255) / 255, blue: Double(h & 255) / 255) }
    static let base = hex(0x1E1E2E), mantle = hex(0x181825), surface = hex(0x313244)
    static let subtext = hex(0xA6ADC8), text = hex(0xCDD6F4), yellow = hex(0xF9E2AF), accent = hex(0x338CED)
    static let holdDash: [CGFloat] = [6, 4]
}

extension View {
    func card() -> some View { background(Theme.mantle, in: .rect(cornerRadius: 10)) }
    /// Wraps instead of being cut off.
    func whole() -> some View { fixedSize(horizontal: false, vertical: true) }
}

struct Root: View {
    @ObservedObject var m: Model
    @FocusState private var typing: Bool

    var body: some View {
        VStack(spacing: 12) {
            top
            if let trouble = m.trouble { warning(trouble).padding(10).frame(maxWidth: .infinity, alignment: .leading).card() }
            HStack(alignment: .top, spacing: 14) {
                if let index = m.index, !index.tickers.isEmpty { list(index.tickers) }
                if let result = m.result { Detail(m: m, r: result) } else { empty }
            }.frame(maxHeight: .infinity)
            if let tally = m.index.flatMap({ tallyText($0.tally) }) {
                Text(tally).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
            }
        }
        .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.base).foregroundStyle(Theme.text).font(.system(size: 13))
        .onAppear { typing = true }
    }

    private var top: some View {
        HStack(spacing: 10) {
            Text("Argus").font(.system(size: 17, weight: .semibold))
            TextField("Any ticker: NVDA, GLD, BTC-USD", text: $m.typed)
                .textFieldStyle(.roundedBorder).frame(width: 250).focused($typing)
                .onSubmit { m.test() }.disabled(m.running != nil).accessibilityLabel("Ticker to test")
            Button("Test") { m.test() }.disabled(m.running != nil || clean(m.typed).isEmpty).accessibilityLabel("Test this ticker")
            if let line = m.running {
                ProgressView().controlSize(.small).accessibilityLabel("Running")
                Text(line).foregroundStyle(Theme.subtext).lineLimit(2).whole()
                Button("Stop") { m.stop() }.accessibilityLabel("Stop the test")
            }
            Spacer(minLength: 0)
        }
    }

    private func list(_ tickers: [Listed]) -> some View {
        ScrollView {
            VStack(spacing: 2) {
                ForEach(tickers, id: \.ticker) { t in
                    let on = t.ticker == m.result?.ticker
                    Button { m.open(t.ticker) } label: {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(t.ticker).fontWeight(.semibold)
                            Text(t.name).font(.system(size: 11)).foregroundStyle(Theme.subtext).whole()
                        }
                        .multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading).padding(8)
                        .background(on ? Theme.surface : .clear, in: .rect(cornerRadius: 7)).contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .contextMenu { Button("Remove") { m.remove(t.ticker) }.disabled(m.running != nil) }
                    .accessibilityLabel("Open \(t.ticker), \(t.name)").accessibilityAddTraits(on ? .isSelected : [])
                }
            }.padding(6)
        }.frame(width: 150).card()
    }

    private var empty: some View {
        VStack(spacing: 10) {
            Text(m.index?.tickers.isEmpty == false ? "Nothing open" : "Nothing tested yet").font(.system(size: 20, weight: .semibold))
            Text("Type a ticker above, such as NVDA, GLD or BTC-USD, and press Return.")
            Text("Argus tests some simple trading rules on its history, and says whether any beat just holding it.").foregroundStyle(Theme.subtext)
        }.multilineTextAlignment(.center).padding(30).frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

func warning(_ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
        Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.yellow).accessibilityLabel("Warning")
        Text(text).whole().textSelection(.enabled)
    }
}
