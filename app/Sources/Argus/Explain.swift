import ArgusCore
import SwiftUI

private let days = { let f = DateFormatter(); f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = "yyyy-MM-dd"; return f }()
var today: String { days.string(from: .now) }

func quiet(_ text: String) -> some View { Text(text).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }

/// Something with short lines that say more behind a "?".
protocol Explains: View { var m: Model { get } }

extension Explains {
    /// A short line, and the whole of it behind a "?".
    @ViewBuilder func explained(_ id: String, _ short: String, _ long: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 4) { quiet(short); Spacer(minLength: 0); ask("help/\(id)", "this") }
            if m.open["help/\(id)"] ?? false { answer(long) }
        }
    }

    func ask(_ key: String, _ name: String) -> some View {
        let on = m.open[key] ?? false
        return Button { withAnimation(Motion.open) { m.open[key] = !on } } label: {
            Image(systemName: on ? "questionmark.circle.fill" : "questionmark.circle").font(.system(size: 13)).foregroundStyle(on ? Theme.text : Theme.subtext).frame(width: 24, height: 20).contentShape(.rect)
        }.padding(.trailing, -5).buttonStyle(PressStyle()).help("What this means").accessibilityLabel("How to read \(name)").accessibilityValue(on ? "Open" : "Closed")
    }

    func answer(_ all: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) { ForEach(all, id: \.self) { Text($0).whole() } }
            .font(.system(size: 12)).lineSpacing(2).foregroundStyle(Theme.text.opacity(0.85)).padding(10).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.surface.opacity(0.45), in: .rect(cornerRadius: 8)).transition(Motion.arrive(from: -4))
    }
}
