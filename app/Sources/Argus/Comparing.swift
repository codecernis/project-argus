import Accessibility
import ArgusCore
import SwiftUI

/// Everything a mix's answer depends on.
private struct MixQuestion: Equatable { let tickers: [String], currency, range: String, mix: Watchlist.Mix }

/// Tickers side by side: which ones, in what currency and range, and the engine's answer. Kept apart from `Model`, so opening one and coming back finds it as it was.
final class Comparing: ObservableObject {
    /// For screenshots: how far across the chart the pointer is.
    var pointed: Double?
    static let most = CompareView.most
    /// Yellow and lavender, since the ticker page's fifth and sixth look like others here to some colour-blind eyes. The last two draw no line.
    static let colors = Theme.lines.prefix(4) + [Theme.lines[8], Theme.lavender, Theme.lines[6], Theme.lines[7]]
    static let currencies = ["MYR", "USD", "SGD", "EUR", "GBP", "JPY", "AUD", "HKD", "CNY"]
    static let ranges = ["YTD", "1Y", "5Y", "Max"]

    /// One ticker in it, with the colour it keeps while others come and go.
    struct Pick: Identifiable, Equatable {
        let ticker, name: String
        let slot: Int
        var id: String { ticker }
        var color: Color { Comparing.colors[slot] }
    }
    /// The test that's running before there's an answer.
    struct Running { var ticker: String, at: Int, of: Int, line: String }

    @Published private(set) var picks: [Pick] = [] { didSet { if picks.map(\.ticker) != oldValue.map(\.ticker) { resplit() } } }
    @Published private(set) var currency = "MYR"
    @Published private(set) var range = "5Y"
    @Published private(set) var reply: Compared?
    @Published private(set) var loading = false
    @Published private(set) var trouble: String?
    /// Which were left out, and why.
    @Published private(set) var leftOut: [String] = []
    /// The same ones, to try again.
    @Published private(set) var dropped: [Found] = []
    @Published private(set) var testing: Running?
    /// The strategies beside the page, and the one it explains. Only one panel is open at a time.
    @Published var panel = false { didSet { if panel { mixing = false } } }
    @Published var strategy: String?
    /// The watchlist it was opened from, or last saved as.
    @Published var list: String?
    /// The strategy the ranking goes by, or nil for the typical one.
    @Published var rankedBy: String? {
        didSet { if rankedBy != oldValue, let first = reply?.ranked(by: rankedBy).first { say("Ranked again. First is \(first.ticker), \(first.above) a year against just holding.") } }
    }

    // The mix
    @Published var mixing = false
    /// How it's split, once the panel has been opened for these tickers.
    @Published private(set) var split: Watchlist.Mix? { didSet { if let split { splits.keep(split, for: picks.map(\.ticker)) } } }
    private var splits = Splits()
    /// The newest answer, which may be to an older question. `mixFresh` says.
    @Published private(set) var mixed: Mixed?
    @Published private(set) var mixWaiting = false
    @Published private(set) var mixTrouble: String?
    /// The question `mixed` answers.
    private var mixedFor: MixQuestion?, askingFor: MixQuestion?
    private var mixAsked = 0
    /// Where a slider's moves began, so every step is worked out from there, by mouse or arrow key, until something else is touched.
    private var began: (moving: Int, weights: [Int])?
    private var sliding = false

    // Adding one
    @Published private(set) var adding = false
    @Published var words = "" { didSet { if words != oldValue { marked = 0; search() } } }
    @Published private(set) var found: [Found] = []
    @Published private(set) var searching = false
    @Published private(set) var searchTrouble: String?
    /// The row Return takes.
    @Published var marked = 0
    private var tested: [Listed] = []

    let home: Home
    /// A test finished, so the list of tested tickers has to be read again.
    var finished: () -> Void = {}
    /// An answer is here, or there won't be one. `--time` waits for it.
    var answered: () -> Void = {}

    private let talker = Talker("compare"), finder = Talker("serve")
    private var live = false, remembers = false
    private var asked = 0, searched = 0
    /// The currency last picked in the menu, which a watchlist's own doesn't change.
    private var preferred = "MYR"
    private var work: Task<Void, Never>?, waiting: Task<Void, Never>?
    private var engine: Engine?
    /// Still to be tested, and already tested this time round.
    private var unfinished: [String] = [], ran: Set<String> = []
    /// Testing ones that already have figures, which stay if it fails or is stopped.
    private var renewing = false

    init(home: Home) { self.home = home }

    /// Lets it run the engine. Pictures never call this. Only the real window remembers the currency.
    func goLive(remembering: Bool = true) {
        (live, remembers) = (true, remembering)
        if remembering, let told = UserDefaults.standard.string(forKey: "compare.currency"), Self.currencies.contains(told) { (currency, preferred) = (told, told) }
    }

    /// Not tested yet, so it has no page to open.
    func waits(_ ticker: String) -> Bool { unfinished.contains(ticker) || (loading || testing != nil) && reply?.tickers.contains { $0.ticker == ticker } != true }
    /// Said aloud by VoiceOver, for what changes away from where it's reading.
    private func say(_ text: String, first: Bool = false) {
        guard live else { return }
        var said = AttributedString(text)
        if first { said.accessibilitySpeechAnnouncementPriority = .high }       // or the next one would cut it off
        AccessibilityNotification.Announcement(said).post()
    }

    func has(_ ticker: String) -> Bool { picks.contains { $0.ticker == ticker } }
    /// A ticker's colour, or plain for one that has just been taken out.
    func color(_ ticker: String) -> Color { picks.first { $0.ticker == ticker }?.color ?? Theme.grey }

    // MARK: What's in it

    func start(_ ticker: String, _ name: String) {
        leave()
        splits = Splits()
        (picks, reply, trouble, leftOut, panel, strategy, range) = ([Pick(ticker: ticker, name: name, slot: 0)], nil, nil, [], false, nil, "5Y")
        (mixing, split, mixed) = (false, nil, nil)
        (rankedBy, list, currency, dropped) = (nil, nil, preferred, [])
        open()
        ask()
    }

    /// A saved watchlist: its tickers, in its currency.
    func load(_ saved: Watchlist) {
        leave()
        let named = (try? home.index())?.tickers ?? []
        splits = Splits()
        picks = saved.tickers.prefix(Self.most).enumerated().map { slot, t in Pick(ticker: t, name: named.first { $0.ticker == t }?.name ?? t, slot: slot) }
        (reply, trouble, leftOut, panel, strategy, range) = (nil, nil, [], false, nil, "5Y")
        (rankedBy, list, currency, ran, dropped) = (nil, saved.id, saved.currency, [], [])
        // Saved with a mix, so it opens with it.
        let kept = saved.mix.flatMap { $0.weights.count == picks.count && (2...4).contains(picks.count) ? $0 : nil }
        (mixing, split, mixed, mixTrouble) = (kept != nil, kept, nil, nil)
        ask()
    }

    /// Several at once and one question, for `--time`.
    func begin(_ tickers: [String]) {
        (mixing, split, mixed) = (false, nil, nil)
        picks = tickers.prefix(Self.most).enumerated().map { Pick(ticker: $1, name: $1, slot: $0) }
        ask()
    }

    func add(_ f: Found) {
        adding = false
        guard picks.count < Self.most, !has(f.ticker) else { return }
        let slot = (0...).first { n in !picks.contains { $0.slot == n } }!
        picks.append(Pick(ticker: f.ticker, name: f.name, slot: slot))
        (leftOut, dropped) = ([], [])
        ran.remove(f.ticker)
        ask()
    }

    /// Puts back those left out, to be tested once more.
    func retry() {
        for f in dropped where picks.count < Self.most && !has(f.ticker) {
            picks.append(Pick(ticker: f.ticker, name: f.name, slot: (0...).first { n in !picks.contains { $0.slot == n } }!))
            ran.remove(f.ticker)
        }
        (leftOut, dropped) = ([], [])
        ask()
    }

    func remove(_ ticker: String) {
        picks.removeAll { $0.ticker == ticker }
        recolor()
        (leftOut, dropped) = ([], [])
        if testing?.ticker == ticker { engine?.stop() }
        ask()
    }

    /// Six get lines, so nobody keeps one of the two colours that were only picked for dots.
    private func recolor() {
        guard picks.count <= 6 else { return }
        for i in picks.indices where picks[i].slot > 5 {
            let free = (0...5).first { n in !picks.contains { $0.slot == n } }!
            picks[i] = Pick(ticker: picks[i].ticker, name: picks[i].name, slot: free)
        }
    }

    func show(range: String) {
        guard range != self.range else { return }
        self.range = range
        ask()
    }

    func use(currency: String) {
        preferred = currency
        if remembers { UserDefaults.standard.set(currency, forKey: "compare.currency") }
        guard currency != self.currency else { return }
        self.currency = currency
        ask()
    }

    // MARK: Asking

    func ask() {
        asked += 1      // at once, so an answer to what was there before can't pass for this one
        guard picks.count > 1 else {
            (reply, loading, trouble, panel, strategy) = (nil, false, nil, false, nil)
            dropMix()
            return
        }
        // While a test runs, it's asked once that's done.
        guard live, work == nil else { return }
        (loading, trouble) = (true, nil)
        dropMix()       // the answer asks for it again
        do { try listen() } catch { return fail(explain(error)) }
        talker.ask(CompareAsk(id: asked, tickers: picks.map(\.ticker), currency: currency, range: range))
    }

    /// One engine answers both the comparison and the mix.
    private func listen() throws {
        try talker.start { [self] line in heard(line) } ended: { [self] in
            if mixWaiting { failMix("The mix stopped before it answered.") }
            if loading { fail("The comparison stopped before it answered.") }
        }
    }

    /// The old answer goes too, or it would sit under choices it doesn't match.
    private func fail(_ why: String) {
        (reply, loading, trouble, panel, strategy) = (nil, false, why, false, nil)
        say(why, first: true)
        answered()
    }

    private func heard(_ line: Data) {
        let read = JSONDecoder()
        guard let head = try? read.decode(CompareHead.self, from: line) else { return }
        // A mix's questions are numbered below nothing, so the two can't be taken for each other.
        if head.id < 0 { return heardMix(line) }
        guard head.id == asked else { return }      // an older question's answer
        if let why = head.trouble { return fail(why) }
        if let untested = head.untested, !untested.isEmpty {
            loading = false
            // One that was just tested and still isn't there would be tested for ever.
            let stuck = untested.filter(ran.contains)
            if stuck.isEmpty { return test(untested) }
            for t in stuck { drop(t, because: "its test finished, but the result can't be read.") }
            return ask()
        }
        guard let got = try? read.decode(Compared.self, from: line) else { return fail("The answer couldn't be read.") }
        let new = CompareView(got.tickers.count), changed = reply.map { CompareView($0.tickers.count) != new } ?? (new != .full)
        (reply, loading) = (got, false)
        say("Compared \(got.tickers.map(\.ticker).joined(separator: ", ")).\(changed ? new.left.map { " " + $0 } ?? "" : "")")
        if let strategy, got.grid?.strategies.contains(where: { $0.id == strategy }) != true { self.strategy = nil }
        if got.grid == nil { panel = false; mixing = false }
        // The figures it was counted from may be newer than the mix's.
        if mixShown { askMix() } else { mixed = nil }
        answered()
    }

    // MARK: The mix

    /// Two to four, with an answer to put it beside.
    var canMix: Bool { (2...4).contains(picks.count) && reply?.grid != nil }
    var mixShown: Bool { mixing && canMix }
    /// What a question about the mix would say now.
    private var question: MixQuestion? { split.map { MixQuestion(tickers: picks.map(\.ticker), currency: currency, range: range, mix: $0) } }
    /// Whether the answer is to what's chosen now. If not, it's dimmed until the new one comes.
    var mixFresh: Bool { mixed != nil && !mixWaiting && mixedFor == question }
    /// It doesn't hang on the weights, so it stays put through a drag.
    var mixLuck: String? { mixedFor?.mix.strategy == split?.strategy && mixedFor?.tickers == question?.tickers ? mixed?.luck : nil }
    /// The answer, if it can be drawn over the comparison that's showing: same tickers, currency and range.
    var mixDrawn: Mixed? {
        guard mixShown, let mixed, let was = mixedFor, let reply, was.tickers == picks.map(\.ticker), was.currency == reply.currency, was.range == reply.range else { return nil }
        return mixed
    }

    func toggleMix() {
        guard !mixing else { return mixing = false }
        (panel, strategy, mixing) = (false, nil, true)
        if split == nil { split = splits.fresh(picks.count) }
        if !mixFresh { askMix() }
    }

    /// A slider was taken hold of, or let go.
    func slide(_ moving: Int, _ held: Bool) {
        sliding = held
        // The answer may have come while it was held, when nothing was said.
        if !held, mixFresh, let mixed, let split { say(mixed.spoken(split.weights)) }
    }

    func drag(_ i: Int, to value: Double) {
        guard let now = split else { return }
        if began?.moving != i { began = (i, now.weights) }
        set(Watchlist.Mix(weights: sharing(began?.weights ?? now.weights, moving: i, to: Int(value.rounded())), strategy: now.strategy, reset: now.reset))
    }

    func use(strategy: String) { began = nil; if let now = split { set(Watchlist.Mix(weights: now.weights, strategy: strategy, reset: now.reset)) } }
    func use(reset: Bool) { began = nil; if let now = split { set(Watchlist.Mix(weights: now.weights, strategy: now.strategy, reset: reset)) } }

    private func set(_ next: Watchlist.Mix) {
        guard next != split else { return }
        split = next
        askMix()
    }

    /// The newest question wins. While the comparison is on its way, its answer asks.
    private func askMix() {
        guard live, !loading, work == nil, mixShown, let question, question.tickers.allSatisfy({ t in reply?.tickers.contains { $0.ticker == t } == true }) else { return }
        mixAsked += 1
        (mixWaiting, mixTrouble, askingFor) = (true, nil, question)
        do { try listen() } catch { return failMix(explain(error)) }
        talker.ask(MixAsk(id: -mixAsked, tickers: question.tickers, currency: question.currency, range: question.range, mix: question.mix))
    }

    private func heardMix(_ line: Data) {
        guard mixWaiting, let got = try? JSONDecoder().decode(MixReply.self, from: line), got.id == -mixAsked else { return }
        if let why = got.trouble { return failMix(why) }
        if let untested = got.untested, !untested.isEmpty { return failMix("\(untested.joined(separator: ", ")) \(untested.count == 1 ? "isn't" : "aren't") tested any more. Try again to test.") }
        guard let answer = got.mix else { return failMix("The mix's answer couldn't be read.") }
        (mixed, mixedFor, mixWaiting) = (answer, askingFor, false)
        if !sliding, let split { say(answer.spoken(split.weights)) }
        answered()
    }

    private func failMix(_ why: String) {
        (mixed, mixWaiting, mixTrouble) = (nil, false, why)
        say(why, first: true)
        answered()
    }

    /// No answer is awaited any more.
    private func dropMix() {
        mixAsked += 1
        (mixWaiting, mixTrouble) = (false, nil)
    }

    /// Other tickers start equal, unless they've been split before. Above four, or under two, there's no mix.
    private func resplit() {
        dropMix()
        (mixed, began, sliding) = (nil, nil, false)
        if !(2...4).contains(picks.count) { (mixing, split) = (false, nil) }
        else { split = splits.of(picks.map(\.ticker)) ?? (mixing ? splits.fresh(picks.count) : nil) }
    }

    private func drop(_ ticker: String, because why: String) {
        guard let pick = picks.first(where: { $0.ticker == ticker }) else { return }
        dropped.append(Found(ticker: ticker, name: pick.name))
        picks.removeAll { $0.ticker == ticker }
        recolor()
        leftOut.append("\(ticker) was left out: \(why)")
        say("\(ticker) was left out: \(why)", first: true)
    }

    // MARK: Testing what isn't tested

    /// Newer prices for those whose figures are old.
    func renew(_ old: [String]) {
        guard live, work == nil, !loading else { return }
        leftOut.removeAll { $0.contains("couldn't be tested again") }       // the last try's, while one left out stays said
        test(old, renewing: true)
    }

    /// One at a time. One that fails is left out, and the rest carry on.
    private func test(_ untested: [String], renewing: Bool = false) {
        guard live, work == nil else { return }
        self.renewing = renewing
        unfinished = untested.filter(has)
        let all = unfinished
        work = Task {
            for (i, ticker) in all.enumerated() where has(ticker) {
                if Task.isCancelled { return }        // left before it could start
                let one = Engine()
                engine = one
                testing = Running(ticker: ticker, at: i + 1, of: all.count, line: "Starting")
                say("Testing \(ticker), \(i + 1) of \(all.count)")
                var last = "", problem: String?
                do {
                    let code = try await one.run(["run", ticker]) { last = $0; if !Task.isCancelled { testing?.line = $0 } }
                    if code != 0 { problem = last.isEmpty ? "the engine stopped without saying why." : last }
                } catch { problem = explain(error) }
                if Task.isCancelled { return }        // whoever cancelled has tidied up
                unfinished.removeAll { $0 == ticker }
                if let problem, renewing, has(ticker) { leftOut.append("\(ticker) couldn't be tested again, so these are its older figures: \(problem)"); say(leftOut.last!, first: true) }
                else if let problem { drop(ticker, because: problem) }
                else { ran.insert(ticker); finished() }
            }
            if Task.isCancelled { return }
            (work, testing, engine, unfinished) = (nil, nil, nil, [])
            ask()
        }
    }

    private func halt() {
        work?.cancel()
        engine?.stop()
        (work, testing, engine, unfinished) = (nil, nil, nil, [])
    }

    /// The Stop button: those not finished are left out, and it carries on with the rest.
    func stop() {
        guard work != nil else { return }
        let gone = renewing ? [] : unfinished.filter(has)
        halt()
        dropped += picks.filter { gone.contains($0.ticker) }.map { Found(ticker: $0.ticker, name: $0.name) }
        picks.removeAll { gone.contains($0.ticker) }
        recolor()
        if !gone.isEmpty { leftOut.append("Stopped. \(gone.formatted(.list(type: .and).locale(Locale(identifier: "en_GB")))) \(gone.count == 1 ? "was" : "were") left out, because \(gone.count == 1 ? "it wasn't" : "they weren't") tested."); say(leftOut.last!, first: true) }
        finished()      // one may have finished just as Stop was pressed
        ask()
    }

    /// Going elsewhere. Nothing keeps running behind the page.
    func leave() {
        halt()
        asked += 1
        dropMix()
        (adding, loading, began, sliding) = (false, false, nil, false)
    }

    /// Back on the page: a result may have changed meanwhile.
    func resume() {
        ran = []
        ask()
    }

    func quit() { halt(); talker.stop(); finder.stop() }

    func explain(_ error: any Error) -> String {
        guard let missing = error as? Engine.Missing else { return "The engine couldn't start: \(error.localizedDescription)" }
        return "The engine isn't \(missing.path.isEmpty ? "set" : "at \(missing.path)"). Build Argus again with scripts/build-app."
    }

    // MARK: Adding one

    func open() {
        tested = (try? home.index())?.tickers ?? []
        (adding, words, found, searching, searchTrouble, marked) = (true, "", [], false, nil, 0)
    }

    func close() {
        waiting?.cancel()
        searched += 1
        (adding, searching) = (false, false)
    }

    /// Tested ones first, then what the search finds. None that's already here.
    var choices: [Found] {
        let typed = words.trimmingCharacters(in: .whitespaces)
        let first = tested.filter { !has($0.ticker) && (typed.isEmpty || "\($0.ticker) \($0.name)".localizedCaseInsensitiveContains(typed)) }.map { Found(ticker: $0.ticker, name: $0.name) }
        return typed.isEmpty ? first : first + found.filter { f in !has(f.ticker) && !first.contains { $0.ticker == f.ticker } }
    }
    func isTested(_ ticker: String) -> Bool { tested.contains { $0.ticker == ticker } }

    func move(_ by: Int) { marked = min(max(0, marked + by), max(0, choices.count - 1)); sayMarked() }
    /// The row Return takes, since the typing stays in the box.
    private func sayMarked() { let all = choices; if all.indices.contains(marked) { say("\(all[marked].ticker), \(all[marked].name), \(marked + 1) of \(all.count)") } }
    func enter() {
        let all = choices
        if !searching || isTested(all.indices.contains(marked) ? all[marked].ticker : ""), all.indices.contains(marked) { add(all[marked]) }
    }

    private func search() {
        waiting?.cancel()
        searched += 1
        let id = searched, typed = words.trimmingCharacters(in: .whitespaces)
        (found, searchTrouble, searching) = ([], nil, live && !typed.isEmpty)
        guard searching else { return }
        waiting = Task {
            try? await Task.sleep(for: .milliseconds(180))
            guard !Task.isCancelled else { return }
            do {
                try finder.start { [self] line in
                    guard let got = try? JSONDecoder().decode(Answer.self, from: line), got.id == searched else { return }
                    (found, searchTrouble, searching) = (got.found, got.trouble, false)
                    if choices.isEmpty { say(got.trouble ?? "Nothing found") } else { sayMarked() }
                } ended: { [self] in
                    if searching { (searching, searchTrouble) = (false, "The search stopped. Type again to restart it.") }
                }
            } catch { return (searching, searchTrouble) = (false, explain(error)) }
            finder.ask(Question(id: id, words: words, exchange: Menus.none.exchanges[0], kind: Menus.none.kinds[0]))
        }
    }

    /// For pictures, which run no engine.
    func pretend(_ names: [(String, String)], reply: Compared? = nil, loading: Bool = false, trouble: String? = nil, leftOut: [String] = [], testing: Running? = nil) {
        picks = names.enumerated().map { Pick(ticker: $1.0, name: $1.1, slot: $0) }
        (self.reply, self.loading, self.trouble, self.leftOut, self.testing) = (reply, loading, trouble, leftOut, testing)
        if let reply { (range, currency) = (reply.range, reply.currency) }
    }
    func pretend(found: [Found]) { self.found = found }
    func pretend(mix: Watchlist.Mix, answer: Mixed? = nil, waiting: Bool = false, trouble: String? = nil) {
        (mixing, split, mixed, mixWaiting, mixTrouble) = (true, mix, answer, waiting, trouble)
        mixedFor = answer == nil ? nil : question
    }
}
