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

    /// Every tested ticker is listed, not only the last few.
    @Published var all = false

    // Jokes
    @Published private(set) var greeting = "Let's noodle. Responsibly."
    @Published private(set) var quip = "Noodling, with leverage"
    private var greetings = Deck(Jokes.greetings), quips = Deck(Jokes.waits)

    // Result
    @Published private(set) var index: Index?
    /// The last few tested, newest first.
    @Published private(set) var recent: [Listed] = []
    /// What the recent tickers' tiles show.
    @Published private(set) var glances: [String: Glance] = [:]
    @Published private(set) var result: TickerResult?
    /// The strategies are beside the page, and drawn on its chart.
    @Published private(set) var panel = false
    /// The strategy the panel explains. Nil lists them all.
    @Published var selected: String?
    /// What's typed over the list.
    @Published var find = ""
    /// The range the chart had before the panel turned it to this year.
    private var rangeBefore: Int?
    /// The chart takes the whole page.
    @Published var full = false
    /// For screenshots: how far across the chart the pointer is.
    var pointed: Double?
    /// Which of YTD, 1Y, 5Y and Max.
    @Published var range = 2
    @Published var horizon = Horizon.months { didSet { if live { UserDefaults.standard.set(horizon.rawValue, forKey: "horizon") } } }
    /// Which questions and explanations have been opened or closed by hand.
    @Published var open: [String: Bool] = [:]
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
        let told = UserDefaults.standard
        horizon = told.string(forKey: "horizon").flatMap(Horizon.init) ?? .months
        greetings = Deck(Jokes.greetings, seen: told.stringArray(forKey: "greetings") ?? [])
        quips = Deck(Jokes.waits, seen: told.stringArray(forKey: "quips") ?? [])
        greet()
        ask(after: .zero)
    }

    /// Pictures always show the same joke, and don't use any up.
    private func greet() {
        guard live else { return }
        greeting = greetings.next()
        UserDefaults.standard.set(greetings.seen, forKey: "greetings")
    }

    func joke() {
        guard live else { return }
        quip = quips.next()
        UserDefaults.standard.set(quips.seen, forKey: "quips")
    }

    /// Nothing typed or chosen: the joke, the bar and the last few tickers.
    var atRest: Bool { words.isEmpty && !all && plain }

    var tested: [Listed] { index?.tickers ?? [] }
    /// Only what the menus are set to is listed, and tested tickers don't say what they are, so any choice hides them.
    private var plain: Bool { exchange == menus.exchanges[0] && kind == menus.kinds[0] }
    /// Tested tickers to list above the rest: all of them at first, and the ones that match when the search has nothing.
    var shownTested: [Listed] {
        let typed = words.trimmingCharacters(in: .whitespaces)
        if typed.isEmpty { return plain ? tested : [] }
        return searchTrouble == nil && !found.isEmpty ? [] : tested.filter { "\($0.ticker) \($0.name)".localizedCaseInsensitiveContains(typed) }
    }
    /// What's found, without what's already above it.
    var listed: [Found] { found.filter { f in !shownTested.contains { $0.ticker == f.ticker } } }
    func isTested(_ ticker: String) -> Bool { tested.contains { $0.ticker == ticker } }

    func choose(exchange: String? = nil, kind: String? = nil) {
        (self.exchange, self.kind) = settled(exchange: exchange ?? self.exchange, kind: kind ?? self.kind, menus: menus, changed: exchange == nil ? .kind : .exchange)
        all = false
        ask(after: .zero)
    }

    private func ask(after pause: Duration) {
        marked = 0
        trouble = nil
        guard live else { return }
        searching = true
        asked += 1      // at once, so an answer to what was typed before can't pass for this one
        waiting?.cancel()
        waiting = Task {
            if pause > .zero { try? await Task.sleep(for: pause) }
            guard !Task.isCancelled else { return }
            do {
                try finder.start { [self] in menus = $0 } answer: { [self] in
                    guard $0.id == asked else { return }        // an older question's answer
                    (found, searchTrouble, searching) = ($0.found, $0.trouble, false)
                } ended: { [self] in
                    if searching { (found, searching, searchTrouble) = ([], false, "The search stopped. Type again to restart it.") }
                }
            } catch {
                (found, searching, searchTrouble) = ([], false, explain(error))
                return
            }
            finder.ask(Question(id: asked, words: words, exchange: exchange, kind: kind))
        }
    }

    func move(_ by: Int) { marked = min(max(0, marked + by), max(0, listed.count - 1)) }

    /// Return: the marked row, unless nothing is typed or the list is still catching up.
    func enter() {
        guard !words.isEmpty, !searching, listed.indices.contains(marked) else { return }
        open(listed[marked])
    }

    // MARK: Results

    /// The saved result if there is one, otherwise a test.
    func open(_ wanted: Found) {
        trouble = nil
        if isTested(wanted.ticker), let saved = try? home.result(wanted.ticker) { show(saved) } else { test(wanted) }
    }

    private func show(_ found: TickerResult) {
        if found.ticker != result?.ticker { close(); (full, find, open) = (false, "", [:]) }
        if let selected, !found.strategies.contains(where: { $0.id == selected }) { self.selected = nil }
        (result, page) = (found, .result)
    }

    var picked: Placed? { result?.thisYear.first { $0.id == selected } }
    var filter: Filter { Filter(find) }
    /// The strategies on the chart: the chosen one, or those the search finds.
    var drawn: [Strategy] {
        guard panel, let r = result else { return [] }
        let held = r.heldYear, filter = filter
        return picked.map { [$0.strategy] } ?? r.strategies.filter { s in r.thisYear.contains { $0.id == s.id && filter.finds($0, held: held) } }
    }

    /// The list is about this year, so the chart is too while it's open.
    func showStrategies() {
        guard !panel else { return close() }
        (rangeBefore, range, panel) = (range, 0, true)
    }

    private func close() {
        if panel, range == 0, let rangeBefore { range = rangeBefore }
        (rangeBefore, panel, selected) = (nil, false, nil)
    }

    /// Escape closes one thing at a time.
    func escape() {
        switch closes(chosen: selected != nil, panel: panel, full: full) {
        case .strategy: selected = nil
        case .panel: close()
        case .chart: full = false
        case .page: back()
        }
    }

    func back() {
        (page, trouble) = (.search, nil)
        greet()
    }

    func test(_ wanted: Found) {
        guard !busy else { return }
        let from = page
        (testing, page) = (wanted, .testing)
        start(wanted.ticker) { [self] problem in
            reload()
            if let problem { (page, trouble) = (from, problem) }
            else if let fresh = try? home.result(wanted.ticker) { show(fresh) }
            else { (page, trouble) = (from, "The results for \(wanted.ticker) can't be read. Test it again.") }
        } stopped: { [self] in
            reload()        // it may have finished just as Stop was pressed
            page = from
        }
    }

    /// For pictures.
    func show(testing: Found) { (self.testing, page) = (testing, .testing) }

    func remove(_ ticker: String) {
        Task {      // on its own, so a test can start meanwhile
            var last = ""
            do {
                let code = try await Engine().run(["remove", ticker]) { last = $0 }
                reload()
                if code != 0 { trouble = last }
            } catch { trouble = explain(error) }
        }
    }

    /// What can't be read leaves the list as it was.
    private func reload() {
        do {
            index = try home.index()
            recent = Array(home.recent(tested).prefix(4))
            glance()
        } catch { trouble = "The list of tested tickers couldn't be read." }
    }

    /// Reads the tiles' files away from the window, since each can be a few megabytes.
    private func glance() {
        let home = home, wanted = recent.map(\.ticker)
        Task {
            let read = await Task.detached { wanted.reduce(into: [String: Glance]()) { $0[$1] = home.glance($1) } }.value
            if recent.map(\.ticker) == wanted, glances != read { withAnimation(Motion.fade) { glances = read } }
        }
    }

    private func explain(_ error: any Error) -> String {
        guard let missing = error as? Engine.Missing else { return "The engine couldn't start: \(error.localizedDescription)" }
        return "The engine isn't \(missing.path.isEmpty ? "set" : "at \(missing.path)"). Build Argus again with scripts/build-app."
    }

    private func start(_ ticker: String, done: @escaping (String?) -> Void, stopped: @escaping () -> Void) {
        (busy, self.stopped, line, trouble) = (true, false, "Starting", nil)
        Task {
            var last = "", problem: String?
            do {
                let code = try await engine.run(["run", ticker]) { last = $0; line = $0 }
                if code != 0 { problem = last.isEmpty ? "The engine stopped without saying why." : last }
            } catch { problem = explain(error) }
            busy = false
            if self.stopped { stopped() } else { done(problem) }
        }
    }

    func stop() { stopped = true; engine.stop() }
    func quit() { stop(); finder.stop() }
}
