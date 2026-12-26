import Accessibility
import ArgusCore
import SwiftUI

/// The saved watchlists. Read from their file, and changed only by the engine, one change at a time.
final class Watching: ObservableObject {
    @Published private(set) var lists: [Watchlist] = []
    /// What the engine said about a file it couldn't read, or had to set aside.
    @Published private(set) var notice: String?
    @Published private(set) var busy = false

    // The Save card. The name stays until it's saved, so a refusal or Escape loses nothing.
    @Published private(set) var saving = false
    @Published var name = ""
    @Published private(set) var refusal: String?

    // A tile being renamed, or asked about
    @Published private(set) var renaming: String?
    @Published var newName = ""
    @Published private(set) var asking: String?
    @Published private(set) var tileRefusal: String?

    private let home: Home
    private let explain: (any Error) -> String
    private var live = false

    init(home: Home, explain: @escaping (any Error) -> String) {
        (self.home, self.explain) = (home, explain)
        read()
    }

    /// Lets it run the engine. Pictures never call this.
    func goLive() { live = true; read() }

    /// Back on the opening page, in case the file changed meanwhile. Pictures keep what they were given.
    func refresh() { if live { read() } }

    func list(_ id: String?) -> Watchlist? { lists.first { $0.id == id } }

    /// A file that can't be read is handed to the engine to sort out, once, and then read again.
    func read() {
        if let got = try? home.watchlists() { lists = got }
        else if live, !busy {
            busy = true
            Task { await check(); busy = false }
        }
    }

    private func check() async {
        let got = await run(.check)
        notice = got.problem ?? got.said
        say(notice!)
        lists = (try? home.watchlists()) ?? lists
    }

    /// The engine's last line, and the same as a problem if it refused.
    private func run(_ command: WatchCommand) async -> (said: String, problem: String?) {
        var last = ""
        do {
            let code = try await Engine().run(command.arguments) { last = $0 }
            if last.isEmpty { last = code == 0 ? "Done." : "The engine stopped without saying why." }
            return (last, code == 0 ? nil : last)
        } catch { return (explain(error), explain(error)) }
    }

    private func change(_ command: WatchCommand, then: @escaping (_ problem: String?) -> Void) {
        guard live, !busy else { return }
        busy = true
        Task {
            if (try? home.watchlists()) == nil { await check() }
            let got = await run(command)
            busy = false
            read()
            if got.problem == nil, got.said.contains(".damaged-") { notice = got.said }
            say(got.said)
            then(got.problem)
        }
    }

    private func say(_ text: String) {
        guard live else { return }
        AccessibilityNotification.Announcement(text).post()
    }

    func dismissNotice() { notice = nil }

    // MARK: Saving

    func openCard() { (saving, renaming, asking) = (true, nil, nil) }
    func closeCard() { saving = false }
    /// Another comparison: nothing typed for the last one belongs to it.
    func forget() { (saving, name, refusal, renaming, asking, tileRefusal) = (false, "", nil, nil, nil, nil) }

    /// Over the list it came from, or as a new one under the name typed.
    func save(_ c: Comparing, over list: Watchlist?) {
        let tickers = c.picks.map(\.ticker), typed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard tickers.count > 1 else { return }
        let command = list?.updated(tickers: tickers, currency: c.currency) ?? .save(id: nil, name: name, tickers: tickers, currency: c.currency, mix: nil)
        refusal = nil
        change(command) { [self] problem in
            if let problem { return refusal = problem }
            // He may have gone on to another comparison meanwhile.
            guard c.picks.map(\.ticker) == tickers else { return }
            c.list = list?.id ?? lists.first { $0.name.caseInsensitiveCompare(typed) == .orderedSame }?.id
            (saving, name) = (false, "")
        }
    }

    // MARK: Renaming and deleting

    func rename(_ list: Watchlist) { (renaming, newName, asking, tileRefusal) = (list.id, list.name, nil, nil) }
    func ask(delete list: Watchlist) { (asking, renaming, tileRefusal) = (list.id, nil, nil) }
    /// Keep, or Cancel.
    func keep() { (renaming, asking, tileRefusal) = (nil, nil, nil) }

    func commitName() {
        guard let id = renaming else { return }
        tileRefusal = nil
        change(.rename(id: id, name: newName)) { [self] problem in
            if let problem { tileRefusal = problem } else if renaming == id { renaming = nil }
        }
    }

    func delete(_ list: Watchlist) {
        tileRefusal = nil
        change(.delete(id: list.id)) { [self] problem in
            if let problem { tileRefusal = problem } else if asking == list.id { asking = nil }
        }
    }

    /// For pictures, which run no engine.
    func pretend(_ lists: [Watchlist], notice: String? = nil, renaming: String? = nil, asking: String? = nil) {
        (self.lists, self.notice, self.renaming, self.asking) = (lists, notice, renaming, asking)
        newName = list(renaming)?.name ?? ""
    }
    func pretend(card name: String, refusal: String? = nil) { (saving, self.name, self.refusal) = (true, name, refusal) }
}

// MARK: The Save card

/// Where the Save pill is, so its card can open under it.
private struct SaveSpot: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? { nil }
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) { value = value ?? nextValue() }
}

/// In the comparison's header, once there are two to save.
struct SavePill: View {
    @ObservedObject var w: Watching
    @ObservedObject var c: Comparing

    var body: some View {
        if c.picks.count > 1 {
            let list = w.list(c.list), saved = list?.holds(c.picks.map(\.ticker), in: c.currency) == true
            let help = saved ? "Saved as \(list?.name ?? ""). Press to save again or make a copy" : "Save these tickers and the currency as a watchlist"
            Button { if w.saving { w.closeCard() } else { c.close(); w.openCard() } } label: { Label(saved ? "Saved" : "Save", systemImage: saved ? "checkmark" : "bookmark") }
                .buttonStyle(Pill()).help(help).accessibilityLabel(saved ? "Saved as \(list?.name ?? "")" : "Save as a watchlist")
                .anchorPreference(key: SaveSpot.self, value: .bounds) { $0 }
        }
    }
}

extension View {
    /// The card goes over the whole page, under the pill. Not a popover, which pictures can't draw.
    func saveCard(_ w: Watching, _ c: Comparing) -> some View {
        overlayPreferenceValue(SaveSpot.self) { SaveLayer(w: w, c: c, spot: $0) }
    }
}

private struct SaveLayer: View {
    @ObservedObject var w: Watching
    @ObservedObject var c: Comparing
    let spot: Anchor<CGRect>?

    var body: some View {
        GeometryReader { space in
            if w.saving, c.picks.count > 1, let spot {
                let button = space[spot], width = min(320, space.size.width)
                ZStack(alignment: .topLeading) {
                    Color.clear.contentShape(.rect).onTapGesture { w.closeCard() }.accessibilityHidden(true)
                    SaveCard(w: w, c: c).frame(width: width).offset(x: max(0, min(button.maxX - width, space.size.width - width)), y: button.maxY + 6)
                }.frame(width: space.size.width, height: space.size.height, alignment: .topLeading).transition(Motion.arrive(from: -6))
            }
        }
    }
}

/// A name and Save. From a saved list, updating it comes first.
private struct SaveCard: View {
    @ObservedObject var w: Watching
    @ObservedObject var c: Comparing
    @FocusState private var typing: Bool

    var body: some View {
        let list = w.list(c.list)
        VStack(alignment: .leading, spacing: 10) {
            if let list {
                Button { w.save(c, over: list) } label: { Label("Update \"\(shortened(list.name, to: 28))\"", systemImage: "arrow.triangle.2.circlepath") }
                    .buttonStyle(Pill()).disabled(w.busy).help("Save what's here over \(list.name)").accessibilityLabel("Update \(list.name)")
            }
            TextField("", text: $w.name).textFieldStyle(.plain).focused($typing)
                .background(alignment: .leading) { if w.name.isEmpty { Text(list == nil ? "Name this watchlist" : "Or a new name").foregroundStyle(Theme.subtext).accessibilityHidden(true) } }
                // Return takes the first offer, unless a new name has been typed.
                .onSubmit { w.save(c, over: w.name.trimmingCharacters(in: .whitespaces).isEmpty ? list : nil) }
                .onKeyPress(.escape) { w.closeCard(); return .handled }
                .padding(.horizontal, 12).frame(height: 38).background(Theme.base, in: .rect(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(typing ? Theme.accent : Theme.surface, lineWidth: 1.5))
                .help("A name of up to 40 characters").accessibilityLabel(list == nil ? "Name of the watchlist" : "Name for a new watchlist")
            HStack(spacing: 10) {
                Button { w.save(c, over: nil) } label: { Text(list == nil ? "Save" : "Save as new") }
                    .buttonStyle(Pill()).disabled(w.busy).help(list == nil ? "Save this watchlist" : "Save as another watchlist, under the new name")
                if w.busy { ProgressView().controlSize(.small).accessibilityLabel("Saving") }
            }
            if let refusal = w.refusal { warning(refusal).font(.system(size: 12)) }
            quiet("Keeps the tickers and the currency, not the results.")
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.mantle, in: .rect(cornerRadius: 14)).overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Theme.raised)).shadow(color: .black.opacity(0.45), radius: 24, y: 8)
        .task { typing = true }
    }
}

// MARK: The tiles

/// The saved lists on the opening page, in one row that scrolls sideways when they don't fit.
struct WatchTiles: View {
    @ObservedObject var m: Model
    @ObservedObject var w: Watching

    var body: some View {
        if !w.lists.isEmpty || w.notice != nil {
            VStack(spacing: 8) {
                if let notice = w.notice {
                    HStack(alignment: .top, spacing: 8) {
                        warning(notice).font(.system(size: 12))
                        Button { w.dismissNotice() } label: { Image(systemName: "xmark").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.subtext).frame(width: 20, height: 18).contentShape(.rect) }
                            .buttonStyle(PressStyle()).help("Hide this message").accessibilityLabel("Hide the message about watchlists")
                    }
                }
                if !w.lists.isEmpty {
                    Text("Your watchlists").font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.subtext).accessibilityAddTraits(.isHeader)
                    ViewThatFits(in: .horizontal) {
                        row
                        ScrollView(.horizontal) { row.padding(.bottom, 12) }
                    }.fixedSize(horizontal: false, vertical: true)
                }
            }
            .task { w.refresh() }
        }
    }

    /// Narrow enough that a fifth tile peeks in, to show the row scrolls.
    private var row: some View {
        HStack(alignment: .top, spacing: 12) { ForEach(w.lists) { WatchTile(m: m, w: w, list: $0).frame(width: 170) } }
    }
}

private struct WatchTile: View {
    @ObservedObject var m: Model
    @ObservedObject var w: Watching
    let list: Watchlist
    @FocusState private var typing: Bool
    @StateObject private var over = Box(false)

    var body: some View {
        if w.renaming == list.id { renaming } else if w.asking == list.id { asking } else { tile }
    }

    private var tile: some View {
        ZStack(alignment: .topTrailing) {
            Button { m.open(list) } label: {
                VStack(alignment: .leading, spacing: 4) {
                    Text(list.name).font(.system(size: 13, weight: .semibold)).lineLimit(1).padding(.trailing, 22)
                    Text(list.tickers.joined(separator: ", ")).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(1)
                }
                .padding(.horizontal, 12).frame(maxWidth: .infinity, minHeight: 64, alignment: .leading)
                .background(over.value ? Theme.surface.opacity(0.5) : .clear, in: .rect(cornerRadius: 12)).card().contentShape(.rect(cornerRadius: 12))
            }
            .buttonStyle(PressStyle()).animation(Motion.fade, value: over.value).onHover { over.value = $0 }
            .help("Compare \(list.tickers.joined(separator: ", ")) in \(list.currency)").accessibilityLabel(list.spoken)
            Menu {
                Button("Rename") { w.rename(list) }
                Button("Delete") { w.ask(delete: list) }
            } label: { Image(systemName: "ellipsis").foregroundStyle(Theme.subtext).frame(width: 24, height: 20).contentShape(.rect) }
                .menuStyle(.button).menuIndicator(.hidden).buttonStyle(.plain).fixedSize().padding(.top, 6).padding(.trailing, 6)
                .help("Rename or delete \(list.name)").accessibilityLabel("Rename or delete \(list.name)")
        }
    }

    private var renaming: some View {
        boxed {
            HStack(spacing: 4) {
                TextField("", text: $w.newName).textFieldStyle(.plain).focused($typing).font(.system(size: 13, weight: .semibold))
                    .onSubmit { w.commitName() }
                    .onKeyPress(.escape) { w.keep(); return .handled }
                    .padding(.horizontal, 6).frame(height: 24).background(Theme.base, in: .rect(cornerRadius: 6))
                    .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(typing ? Theme.accent : Theme.surface, lineWidth: 1.5))
                    .help("Return saves the name, Escape keeps the old one").accessibilityLabel("New name for \(list.name)")
                small("checkmark", "Save the name") { w.commitName() }.disabled(w.busy)
                small("xmark", "Keep the old name") { w.keep() }
            }
            if let refusal = w.tileRefusal { warning(refusal).font(.system(size: 11)) }
            else { Text(list.tickers.joined(separator: ", ")).font(.system(size: 11)).foregroundStyle(Theme.subtext).lineLimit(1) }
        }.task { typing = true }
    }

    private var asking: some View {
        boxed {
            Text("Delete \(shortened(list.name, to: 13))?").font(.system(size: 13, weight: .semibold)).lineLimit(1).accessibilityLabel("Delete \(list.name)?")
            if let refusal = w.tileRefusal { warning(refusal).font(.system(size: 11)) }
            else { Text("Its tickers and results stay.").font(.system(size: 11)).foregroundStyle(Theme.subtext).whole() }
            HStack(spacing: 8) {
                Button("Delete") { w.delete(list) }.buttonStyle(Pill()).disabled(w.busy).help("Delete the watchlist \(list.name)").accessibilityLabel("Delete \(list.name)")
                Button("Keep") { w.keep() }.buttonStyle(Pill()).help("Keep it. Escape does the same").accessibilityLabel("Keep \(list.name)")
                    .background(Button("") { w.keep() }.keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true))
            }
        }
    }

    private func boxed(@ViewBuilder _ content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 6, content: content).padding(8).frame(maxWidth: .infinity, minHeight: 64, alignment: .leading).card()
    }

    private func small(_ symbol: String, _ what: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Image(systemName: symbol).font(.system(size: 11, weight: .semibold)).frame(width: 20, height: 24).contentShape(.rect) }
            .buttonStyle(PressStyle()).help(what).accessibilityLabel(what)
    }
}
