import ArgusCore
import SwiftUI

private let days = { let f = DateFormatter(); f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = "yyyy-MM-dd"; return f }()
var today: String { days.string(from: .now) }

func quiet(_ text: String) -> some View { Text(text).font(.system(size: 12)).foregroundStyle(Theme.subtext).whole() }

/// Something with short lines that say more behind a "?".
protocol Explains: View { var m: Model { get } }

extension Explains {
    /// A short line, and the whole of it behind a "?".
    @ViewBuilder func explained(_ id: String, _ short: String, _ long: [String], called: String = "this") -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 4) { quiet(short); Spacer(minLength: 0); ask("help/\(id)", called) }
            if m.open["help/\(id)"] ?? false { answer(long) }
        }
    }

    func ask(_ key: String, _ name: String) -> some View {
        let on = m.open[key] ?? false
        return Button { withAnimation(Motion.open) { m.open[key] = !on } } label: {
            Image(systemName: on ? "questionmark.circle.fill" : "questionmark.circle").font(.system(size: 13)).foregroundStyle(on ? Theme.text : Theme.subtext).frame(width: 24, height: 20).contentShape(.rect)
        }.padding(.trailing, -5).buttonStyle(PressStyle()).help("What this means").accessibilityLabel("How to read \(name)").accessibilityValue(on ? "Open" : "Closed")
    }

    func answer(_ all: [String]) -> some View { boxed { ForEach(all, id: \.self) { Text($0).whole() } } }

    private func boxed(@ViewBuilder _ content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 6) { content() }
            .font(.system(size: 12)).lineSpacing(2).foregroundStyle(Theme.text.opacity(0.85)).padding(10).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.surface.opacity(0.45), in: .rect(cornerRadius: 8)).transition(Motion.arrive(from: -4))
    }

    /// Text with its keywords underlined. Clicking one opens what it means, under the text.
    /// It's left unselectable, or selecting would take the click meant for a keyword.
    func worded(_ text: String, in card: String) -> some View {
        var marked = (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(plain(text))
        for range in marked.runs.filter({ $0.link != nil }).map(\.range) {
            marked[range].underlineStyle = .single
            marked[range].foregroundColor = Theme.text
        }
        let keys = wordKeys(in: text), at = { (key: String) in "word/\(card)/\(key)" }
        let toggle = { (key: String) in withAnimation(Motion.open) { m.open[at(key)] = !(m.open[at(key)] ?? false) } }
        return VStack(alignment: .leading, spacing: 6) {
            Text(marked).tint(Theme.text).whole()
                .environment(\.openURL, OpenURLAction { url in
                    guard url.scheme == "argus" else { return .systemAction }
                    toggle(String(url.absoluteString.dropFirst("argus:".count)))
                    return .handled
                })
                // By name too, for VoiceOver.
                .accessibilityActions { ForEach(keys, id: \.self) { key in if let word = words[key] { Button("Explain \(word.title)") { toggle(key) } } } }
            ForEach(keys.filter { m.open[at($0)] ?? false }, id: \.self) { key in
                if let word = words[key] { boxed { Text(word.meaning).whole(); outward("Read more at \(word.from)", word.url) } }
            }
        }
    }

    /// A link to a page, which opens in the browser.
    func outward(_ title: String, _ url: URL) -> some View {
        Link(destination: url) {
            Text("\(Text(title).underline()) \(Text(Image(systemName: "arrow.up.right")).font(.system(size: 10, weight: .semibold)))")
                .foregroundStyle(Theme.text).multilineTextAlignment(.leading).whole()
        }.buttonStyle(.plain).accessibilityLabel("\(title), opens in your browser")
    }
}
