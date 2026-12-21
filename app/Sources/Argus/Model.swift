import AppKit
import ArgusCore
import SwiftUI

enum Page: String { case catalogue = "Strategies", compare = "Compare" }

final class Model: ObservableObject {
    @Published private(set) var index: Index?
    @Published private(set) var file: AssetResults?
    @Published private(set) var status: Status?
    /// The catalogue always shows the whole period, wherever replay had got to.
    @Published var page = Page.catalogue { didSet { if page == .catalogue { pause(); t = last }; save() } }
    @Published var asset = "SPY" { didSet { if asset != oldValue, !loading { changeAsset(); save() } } }
    @Published var rank = Rank.risk { didSet { save() } }
    @Published var span = Span.all { didSet { resetSpan(); save() } }
    @Published var picks = Picks() { didSet { fixSelection(); save() } }
    @Published var selected = "" { didSet { if selected != oldValue { save() } } }
    @Published private(set) var a = 0
    @Published var t = 0
    @Published var playing = false
    @Published var speed = 1
    @Published var hover: Int?
    @Published private(set) var working: String?
    @Published private(set) var share: Double?
    @Published private(set) var trouble: String?

    let home: Home
    private let store: UserDefaults?
    private lazy var engine = Engine(log: home.log)
    private var timer: Timer?
    private var loading = true
    private var lastTry: Date?
    private var stopped = false

    /// `store` is nil in tests and captures, so they never touch Kyle's choices.
    init(home: Home, store: UserDefaults?) {
        self.home = home
        self.store = store
        if let store {
            page = store.string(forKey: "page").flatMap(Page.init) ?? .catalogue
            asset = store.string(forKey: "asset") ?? "SPY"
            rank = store.string(forKey: "rank").flatMap(Rank.init) ?? .risk
            span = store.string(forKey: "span").flatMap(Span.init) ?? .all
            picks = Picks(store.stringArray(forKey: "picks") ?? [])
            selected = store.string(forKey: "selected") ?? ""
        }
        reload()
        if picks.ids.isEmpty, store?.object(forKey: "picks") == nil {
            picks = Picks(["moving_average_cross", "momentum", "buy_the_dip", "argus_forest"].filter { id in strategies.contains { $0.id == id } })
        }
        loading = false
        fixSelection()
    }

    private func save() {
        guard !loading, let store else { return }
        store.set(page.rawValue, forKey: "page")
        store.set(asset, forKey: "asset")
        store.set(rank.rawValue, forKey: "rank")
        store.set(span.rawValue, forKey: "span")
        store.set(picks.ids, forKey: "picks")
        store.set(selected, forKey: "selected")
    }

    // MARK: results

    var strategies: [StrategyInfo] { index?.strategies ?? [] }
    var assets: [AssetInfo] { index?.assets ?? [] }
    var last: Int { file?.last ?? 0 }
    var compared: [StrategyInfo] { picks.ids.compactMap { id in strategies.first { $0.id == id } } }
    func entry(_ id: String) -> Entry? { file?.strategies[id] }
    func sums(_ id: String) -> Sums { entry(id).map { ArgusCore.sums($0.balance, held: $0.held, from: a, to: t, days: file!.days) } ?? Sums() }
    var holding: Sums { file.map { ArgusCore.sums($0.hold, held: nil, from: a, to: t, days: $0.days) } ?? Sums() }
    var notes: [String] { (trouble.map { [$0] } ?? []) + notices(status, index, failed: file?.failed ?? [:]) }

    /// Once something has been shown it stays: if new results can't be read, the old ones do, with a word about it.
    func reload() {
        status = try? home.status()
        guard home.hasResults else { return }
        do {
            let fresh = try home.index()
            let wanted = fresh.assets.contains { $0.ticker == asset } ? asset : fresh.assets.first?.ticker
            guard let wanted else { trouble = trouble ?? "No asset could be tested. The log says why."; return }
            show(try home.asset(wanted), keepDay: wanted == asset)
            index = fresh
            if wanted != asset { asset = wanted }
            if !loading { var kept = picks; kept.keep(only: strategies.map(\.id)); if kept != picks { picks = kept } }
        } catch {
            trouble = "The \(file == nil ? "" : "new ")results couldn't be read. Refresh now to make them again."
        }
    }

    private func changeAsset() {
        guard asset != file?.ticker else { return }
        pause()
        do { show(try home.asset(asset), keepDay: false) } catch {
            trouble = "The results for \(asset) couldn't be read. Refresh now to make them again."
            if let shown = file?.ticker { asset = shown }
        }
    }

    private func show(_ new: AssetResults, keepDay: Bool) {
        let wasAtEnd = file == nil || t >= last, day = t
        // Everything that points into the lists moves before they change size.
        hover = nil
        a = 0
        t = 0
        file = new
        a = span.start(last: last, days: new.days)
        t = keepDay && !wasAtEnd ? min(max(day, a), last) : last
    }

    private func resetSpan() {
        pause()
        guard let file else { return }
        hover = nil
        a = span.start(last: last, days: file.days)
        t = last
    }

    private func fixSelection() {
        if !loading, !picks.ids.contains(selected) { selected = picks.ids.first ?? "" }
    }

    func open(_ id: String) {
        picks.include(id)
        selected = id
        page = .compare
    }

    // MARK: keeping current

    func refreshIfNeeded() {
        guard lastTry.map({ Date.now.timeIntervalSince($0) > 600 }) ?? true else { return }       // not on every click while offline
        if needsRun(status, index) || needsRefresh(status, assets: assets.count, now: .now) { refresh(asked: false) }
    }

    func refresh(asked: Bool = true) {
        guard working == nil else { return }
        lastTry = .now
        trouble = nil
        working = "Getting prices"
        stopped = false
        let before = status?.checked
        Task {
            defer { working = nil; share = nil; reload() }
            do {
                let reached = try await engine.run(["refresh"]) { _ in } == 0
                if stopped { return }
                status = try? home.status()
                if !reached, status?.checked == before { trouble = "The engine stopped before it could check prices. These are the last results."; return }
                if !reached, !asked, !needsRun(status, index) { return }        // same prices, so the same results
                guard FileManager.default.fileExists(atPath: home.url.appendingPathComponent("prices/status.json").path) else { trouble = "The engine couldn't save any prices."; return }
                working = "Testing strategies"
                var latest = ""
                let code = try await engine.run(["run"]) { [weak self] text in
                    latest = text
                    if let done = progress(text) { self?.share = done }
                }
                if stopped { return }
                if latest.contains("no prices"), status?.problems.isEmpty == false { return }      // the notice says why
                if code != 0 { trouble = "The engine stopped before it finished. These are the last results." }
            } catch Engine.Failure.missing(let path) {
                trouble = path.isEmpty ? "This copy of Argus doesn't know where its engine is. Build it again with scripts/build-app." : "The engine isn't at \(path). Build Argus again with scripts/build-app."
            } catch {
                trouble = "The engine couldn't start: \(error.localizedDescription)"
            }
        }
    }

    func stopEngine() { stopped = true; engine.stop() }
    var hasLog: Bool { FileManager.default.fileExists(atPath: home.log.path) }
    func showLog() { NSWorkspace.shared.open([home.log], withApplicationAt: URL(fileURLWithPath: "/System/Applications/TextEdit.app"), configuration: NSWorkspace.OpenConfiguration()) }

    // MARK: replay

    var firstDay: Int { min(a + 20, max(a, last - 1)) }
    func toggle() { playing ? pause() : play() }
    func pause() { timer?.invalidate(); timer = nil; if playing { playing = false } }
    private func play() {
        guard file != nil, last > a else { return }
        if t >= last { t = firstDay }
        playing = true
        timer = Timer.scheduledTimer(withTimeInterval: 1 / 30, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.t = min(self.last, self.t + max(1, (self.last - self.a) / 1200) * self.speed)     // about 40 s at 1x
                if self.t >= self.last { self.pause() }
            }
        }
    }
}
