import ArgusCore
import SwiftUI

enum Page { case search, testing, result }

final class Model: ObservableObject {
    @Published var page = Page.search
    @Published var trouble: String?

    // Search
    @Published var words = "" { didSet { if words != oldValue { ask(after: .milliseconds(180)) } } }
    @Published private(set) var exchange = Menus.none.exchanges[0]
    @Published private(set) var kind = Menus.none.kinds[0]
    @Published private(set) var menus = Menus.none
    @Published var found: [Found] = []
    @Published var searching = false
    @Published var searchTrouble: String?
    /// The row Return opens.
    @Published var marked = 0

    // Result
    @Published private(set) var index: Index?
    @Published private(set) var result: TickerResult?
    /// Nil shows every strategy.
    @Published var selected: String?
    @Published var hidden = false
    /// The engine's last printed line, and what it's testing.
    @Published var line = ""
    @Published private(set) var testing = Found(ticker: "", name: "")

    let home: Home
    private let engine = Engine(), finder = Finder()
    private var live = false, busy = false, stopped = false, asked = 0
    private var waiting: Task<Void, Never>?

    init(home: Home) {
        self.home = home
        reload()
    }

    // MARK: Search

    /// Starts the search engine. Screenshots never call this.
    func goLive() {
        live = true
        ask(after: .zero)
    }

    var tested: [Listed] { index?.tickers ?? [] }
    /// What's found, without what the page already lists as tested.
    var listed: [Found] { words.isEmpty ? found.filter { f in !tested.contains { $0.ticker == f.ticker } } : found }

    func choose(exchange: String? = nil, kind: String? = nil) {
        (self.exchange, self.kind) = settled(exchange: exchange ?? self.exchange, kind: kind ?? self.kind, menus: menus, changed: exchange == nil ? .kind : .exchange)
        ask(after: .zero)
    }

    private func ask(after pause: Duration) {
        marked = 0
        guard live else { return }
        searching = true
        waiting?.cancel()
        waiting = Task {
            if pause > .zero { try? await Task.sleep(for: pause) }
            guard !Task.isCancelled else { return }
            do {
                try finder.start { [self] in menus = $0 } answer: { [self] in
                    guard $0.id == asked else { return }        // an older question's answer
                    (found, searchTrouble, searching) = ($0.found, $0.trouble, false)
                } ended: { [self] in
                    if searching { (searching, searchTrouble) = (false, "The search stopped. Type again to restart it.") }
                }
            } catch {
                (searching, searchTrouble) = (false, explain(error))
                return
            }
            asked += 1
            finder.ask(Question(id: asked, words: words, exchange: exchange, kind: kind))
        }
    }

    func move(_ by: Int) { marked = min(max(0, marked + by), max(0, listed.count - 1)) }

    /// Return: the marked row, unless the list is still catching up with the typing.
    func enter() {
        guard !searching, listed.indices.contains(marked) else { return }
        open(listed[marked])
    }

    // MARK: Results

    /// The saved result if there is one, otherwise a test.
    func open(_ wanted: Found) {
        trouble = nil
        if tested.contains(where: { $0.ticker == wanted.ticker }), let saved = try? home.result(wanted.ticker) { show(saved) } else { test(wanted) }
    }

    private func show(_ found: TickerResult) {
        if found.ticker != result?.ticker { (selected, hidden) = (nil, false) }
        if let selected, !found.strategies.contains(where: { $0.id == selected }) { self.selected = nil }
        (result, page) = (found, .result)
    }

    func pick(_ id: String) { selected = selected == id ? nil : id }

    func back() { (page, trouble) = (.search, nil) }

    func test(_ wanted: Found) {
        let from = page
        (testing, page) = (wanted, .testing)
        start(["run", wanted.ticker]) { [self] problem in
            reload()
            if let problem { (page, trouble) = (from, problem) }
            else if let fresh = try? home.result(wanted.ticker) { show(fresh) }
            else { (page, trouble) = (from, "The results for \(wanted.ticker) can't be read. Test it again.") }
        } stopped: { [self] in page = from }
    }

    func remove(_ ticker: String) {
        start(["remove", ticker]) { [self] problem in
            reload()
            trouble = problem
        } stopped: {}
    }

    /// What can't be read leaves the list as it was.
    private func reload() {
        do { index = try home.index() } catch { trouble = "The list of tested tickers couldn't be read." }
    }

    private func explain(_ error: any Error) -> String {
        guard let missing = error as? Engine.Missing else { return "The engine couldn't start: \(error.localizedDescription)" }
        return "The engine isn't \(missing.path.isEmpty ? "set" : "at \(missing.path)"). Build Argus again with scripts/build-app."
    }

    private func start(_ arguments: [String], done: @escaping (String?) -> Void, stopped: @escaping () -> Void) {
        guard !busy else { return }
        (busy, self.stopped, line, trouble) = (true, false, "Starting", nil)
        Task {
            var last = "", problem: String?
            do {
                let code = try await engine.run(arguments) { last = $0; line = $0 }
                if code != 0 { problem = last.isEmpty ? "The engine stopped without saying why." : last }
            } catch { problem = explain(error) }
            busy = false
            if self.stopped { stopped() } else { done(problem) }
        }
    }

    func stop() { stopped = true; engine.stop() }
    func quit() { stop(); finder.stop() }
}
