import ArgusCore
import SwiftUI

enum Page { case search, testing, result, compare }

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
    /// For screenshots: the strategy whose line is pointed at.
    var marks: String?
    /// Which of YTD, 1Y, 5Y and Max.
    @Published var range = 2
    @Published var horizon = Horizon.months { didSet { if live { UserDefaults.standard.set(horizon.rawValue, forKey: "horizon") }; if horizon != oldValue { forget() } } }
    /// Which questions and explanations have been opened or closed by hand.
    @Published var open: [String: Bool] = [:]

    // Settings of your own
    /// Where a strategy's sliders have been dragged to, by its id.
    @Published private(set) var dragged: [String: [Int]] = [:]
    /// The newest answer, and whose it is.
    @Published private(set) var attempt: (strategy: String, got: Attempt)?
    @Published private(set) var attemptTrouble: String?
    /// Every setting left standing for a moment, on this ticker.
    @Published private(set) var tries: Set<String> = []
    // Buying every month
    @Published var monthly = 200
    @Published private(set) var years = 10
    @Published private(set) var plan: Plan?
    @Published private(set) var planTrouble: String?

    /// The engine's last printed line, and what it's testing.
    @Published var line = ""
    @Published private(set) var testing = Found(ticker: "", name: "")

    // Comparing
    let comparing: Comparing
    let watching: Watching
    /// The ticker whose page it was started from, and whether the page showing now was opened from it.
    private var startedOn: String?
    @Published private(set) var fromCompare = false

    let home: Home
    private let engine = Engine(), finder = Talker("serve"), tryer = Talker("try")
    private var live = false, busy = false, stopped = false, asked = 0
    private var waiting: Task<Void, Never>?, settling: Task<Void, Never>?
    private var askedTry = 0, askedPlan = 0, asking = ""
    /// Whether an answer is still on its way.
    private var awaitingTry = false, awaitingPlan = false

    init(home: Home) {
        self.home = home
        comparing = Comparing(home: home)
        watching = Watching(home: home, explain: comparing.explain)
        comparing.finished = { [unowned self] in reload() }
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
        comparing.goLive()
        watching.goLive()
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
                // The first line it prints is the menus, the rest are answers.
                try finder.start { [self] line in
                    if let got = try? JSONDecoder().decode(Answer.self, from: line) {
                        guard got.id == asked else { return }        // an older question's answer
                        (found, searchTrouble, searching) = (got.found, got.trouble, false)
                    } else if let got = try? JSONDecoder().decode(Menus.self, from: line), !got.exchanges.isEmpty, !got.kinds.isEmpty { menus = got }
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
        if found.ticker != result?.ticker { close(); (full, find, open, tries) = (false, "", [:], []) }
        forget()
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
        planAgain()
    }

    private func close() {
        if panel, range == 0, let rangeBefore { range = rangeBefore }
        (rangeBefore, panel, selected) = (nil, false, nil)
    }

    /// The ones in colour. The rest are grey until they're pointed at.
    var bright: Set<String> {
        guard let r = result else { return [] }
        let held = r.heldYear, filter = filter, all = r.thisYear
        return coloured(all.filter { filter.finds($0, held: held) }, of: all, chosen: selected)
    }

    // MARK: Settings of your own

    func values(_ s: Strategy) -> [Int] { dragged[s.id] ?? s.sliders.map { $0.start(horizon) } }
    func yours(_ s: Strategy) -> Attempt? { attempt?.strategy == s.id && dragged[s.id] != nil ? attempt?.got : nil }

    func drag(_ s: Strategy, _ i: Int, to v: Double) {
        let now = values(s), next = pushed(now, i, to: v, s.sliders, order: s.order)
        guard next != now else { return }
        dragged[s.id] = next
        ask(s, next)
    }

    /// Back to where the sliders start, with nothing of yours on the chart.
    func reset(_ s: Strategy) {
        askedTry += 1
        awaitingTry = false
        settling?.cancel()
        dragged[s.id] = nil
        (attempt, attemptTrouble) = (nil, nil)
    }

    /// Opening a strategy that was dragged before brings its line back.
    func again(_ s: Strategy) { if let values = dragged[s.id], attempt?.strategy != s.id { ask(s, values) } }

    private func ask(_ s: Strategy, _ values: [Int]) {
        guard let r = result else { return }
        askedTry += 1
        asking = s.id
        attemptTrouble = nil
        settling?.cancel()
        // Sliding past a setting isn't trying it.
        settling = Task {
            try? await Task.sleep(for: .milliseconds(400))
            if !Task.isCancelled { tries.insert("\(s.id) \(values)") }
        }
        awaitingTry = true
        send(Ask(id: askedTry * 2, ticker: r.ticker, through: r.through, strategy: s.id, values: values)) { [self] in (attempt, attemptTrouble) = (nil, $0) }
    }

    func plan(years: Int) {
        guard years != self.years else { return }
        self.years = years
        planAgain()
    }

    /// The same amount every month makes no sense for what can't be bought.
    var plans: Bool { !["INDEX", "CURRENCY", "FUTURE"].contains(result?.kind ?? "INDEX") }

    func planAgain() {
        guard let r = result, plans else { return }
        askedPlan += 1
        planTrouble = nil
        awaitingPlan = true
        send(Ask(id: askedPlan * 2 + 1, ticker: r.ticker, through: r.through, years: years)) { [self] in (plan, planTrouble) = (nil, $0) }
    }

    /// Strategies' questions have even numbers and the plan's have odd ones.
    private func send(_ question: Ask, trouble: @escaping (String) -> Void) {
        guard live else { return }
        do {
            try tryer.start { [self] line in heard(line) } ended: { [self] in
                if awaitingTry { (attempt, attemptTrouble, awaitingTry) = (nil, "The sliders stopped. Move one to restart them.", false) }
                if awaitingPlan { (plan, planTrouble, awaitingPlan) = (nil, "That stopped. Open it again to restart it.", false) }
            }
            tryer.ask(question)
        } catch { trouble(explain(error)) }
    }

    private func heard(_ line: Data) {
        let read = JSONDecoder()
        if let id = (try? read.decode(Answered.self, from: line))?.id { if id == askedTry * 2 { awaitingTry = false } else if id == askedPlan * 2 + 1 { awaitingPlan = false } }
        if let got = try? read.decode(Attempt.self, from: line) {
            guard got.id == askedTry * 2 else { return }        // an older question's answer
            if got.balance.count == result?.dates.count { attempt = (asking, got) } else { (attempt, attemptTrouble) = (nil, "The saved prices have changed. Test it again to try settings.") }
        } else if let got = try? read.decode(Plan.self, from: line) {
            if got.id == askedPlan * 2 + 1 { (plan, years) = (got, got.years) }
        } else if let got = try? read.decode(Refusal.self, from: line) {
            if got.id == askedTry * 2 { (attempt, attemptTrouble) = (nil, got.trouble) } else if got.id == askedPlan * 2 + 1 { (plan, planTrouble) = (nil, got.trouble) }
        }
    }

    /// A new holding time or fresh prices put every slider back.
    private func forget() {
        askedTry += 1
        askedPlan += 1
        (awaitingTry, awaitingPlan) = (false, false)
        settling?.cancel()
        (dragged, attempt, attemptTrouble, plan, planTrouble) = ([:], nil, nil, nil, nil)
        if panel { planAgain() }
    }

    /// For pictures, which run no engine.
    func pretend(_ s: Strategy, _ values: [Int], _ got: Attempt, plan: Plan? = nil) { (dragged[s.id], attempt, tries, self.plan) = (values, (s.id, got), ["a", "b", "c"], plan) }
    func pretend(plan: Plan) { self.plan = plan }

    // MARK: Comparing

    /// Starts a comparison with the ticker on the page. From one that was opened from a comparison, it's the way back to that.
    func compare() {
        guard let r = result else { return }
        if fromCompare { return back() }
        startedOn = r.ticker
        watching.forget()
        comparing.start(r.ticker, r.name)
        (page, trouble) = (.compare, nil)
    }

    /// A saved watchlist, from the opening page, which Back returns to.
    func open(_ list: Watchlist) {
        (startedOn, fromCompare) = (nil, false)
        watching.forget()
        comparing.load(list)
        (page, trouble) = (.compare, nil)
    }

    /// A ticker's own page, from a comparison. Back returns to it.
    func open(compared: Comparing.Pick) {
        comparing.leave()
        fromCompare = true
        open(Found(ticker: compared.ticker, name: compared.name))
    }

    /// Escape closes one thing at a time.
    func escape() {
        if page == .compare {
            if watching.saving, comparing.picks.count > 1 { watching.closeCard() } else if comparing.adding { comparing.close() } else if comparing.strategy != nil { comparing.strategy = nil } else if comparing.panel { comparing.panel = false } else if comparing.mixShown { comparing.mixing = false } else if comparing.testing != nil { comparing.stop() } else { back() }
            return
        }
        switch closes(chosen: selected != nil, panel: panel, full: full) {
        case .strategy: selected = nil
        case .panel: close()
        case .chart: full = false
        case .page: back()
        }
    }

    func back() {
        if page == .result, fromCompare {
            (fromCompare, page, trouble) = (false, .compare, nil)
            return comparing.resume()
        }
        if page == .compare {
            comparing.leave()
            fromCompare = false
            if let startedOn, let saved = try? home.result(startedOn) { return show(saved) }
        }
        (page, trouble) = (.search, nil)
        greet()
    }

    func test(_ wanted: Found) {
        guard !busy else { return }
        let from = page
        /// Back where it was started. A comparison carries on, and says for itself what went wrong.
        let gone = { [self] (problem: String?) in
            (page, trouble) = (from, problem)
            if from == .compare { (fromCompare, trouble) = (false, nil); comparing.resume() }
        }
        (testing, page) = (wanted, .testing)
        start(wanted.ticker) { [self] problem in
            reload()
            if let problem { gone(problem) }
            else if let fresh = try? home.result(wanted.ticker) { show(fresh) }
            else { gone("The results for \(wanted.ticker) can't be read. Test it again.") }
        } stopped: { [self] in
            reload()        // it may have finished just as Stop was pressed
            gone(trouble)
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
    func quit() { stop(); finder.stop(); tryer.stop(); comparing.quit() }
}

/// Any answer from `argus try`.
private struct Answered: Decodable { let id: Int }
