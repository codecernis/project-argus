import AppKit
import ArgusCore
import SwiftUI

/// `Argus --shots FOLDER [TICKER,TICKER] [NAME,NAME]`: draws set-up states to PNG files and quits. With names, only the ones that end in them. `compare`, `watch` or `mix` in place of tickers draws only the comparisons, the watchlists or the mixes. It runs no engine,
/// and draws the window's own view, so it needs no screen recording permission.
func takeShots(_ window: NSWindow, into folder: String, only: String?, named: [String] = []) {
    Motion.still = true
    let home = Home.standard, wanted = only?.split(separator: ",").map(String.init)
    let comparing = only == "compare", watching = only == "watch", mixing = only == "mix"
    let tickers = ((try? home.index())?.tickers.map(\.ticker) ?? []).filter { !comparing && !watching && !mixing && wanted?.contains($0) ?? true }
    let some = [Found(ticker: "GLD", name: "Gold, as a fund", kind: "Commodities"), Found(ticker: "GC=F", name: "Gold futures", kind: "Commodities"),
                Found(ticker: "GOLD", name: "Gold.com, Inc.", exchange: "NYSE", kind: "Shares"), Found(ticker: "GDX", name: "VanEck Gold Miners ETF", exchange: "NYSE", kind: "Funds")]
    var states: [(String, Double, Double, Model)] = []
    func add(_ name: String, _ w: Double = 1280, _ h: Double = 860, home: Home = home, _ set: (Model) -> Void = { _ in }) {
        let m = Model(home: home)
        set(m)
        states.append((name, w, h, m))
    }
    add("search") { $0.found = some }
    add("search-first", 900, 640, home: Home(URL(fileURLWithPath: "/nonexistent"))) { $0.found = some }
    add("search-small", 900, 640)
    add("search-all", 900, 640) { $0.all = true }
    add("search-typed", 900, 640) { $0.words = "gold"; $0.found = some; $0.marked = 1 }
    add("search-nothing", 900, 640) { $0.words = "zzzz" }
    add("search-error", 900, 640) { $0.words = "NVDAA"; $0.found = some; $0.trouble = "Yahoo has no daily prices for NVDAA. Check the spelling, or it may have stopped trading." }
    add("search-offline", 900, 640) { $0.words = "gold"; $0.searchTrouble = "Couldn't reach Yahoo. Check the network." }
    add("testing", 900, 640) { $0.show(testing: Found(ticker: "GLD", name: "Gold, as a fund")); $0.line = "Testing Breakout (1 of 5)" }
    for t in tickers {
        let open = { (m: Model) in m.open(Found(ticker: t, name: t)) }
        add("\(t)-stock", 1280, 860, open)
        add("\(t)-longer") { open($0); $0.horizon = .longer }
        add("\(t)-full") { open($0); $0.full = true }
        add("\(t)-weeks") { open($0); $0.horizon = .weeks }
        add("\(t)-ytd") { open($0); $0.range = 0 }
        for (name, at) in [("early", 0.25), ("middle", 0.55), ("late", 0.95)] {
            add("\(t)-label-\(name)") { open($0); ($0.range, $0.pointed) = (0, at) }
            add("\(t)-small-label-\(name)", 900, 640) { open($0); $0.showStrategies(); $0.pointed = at }
            add("\(t)-full-label-\(name)", 900, 640) { open($0); $0.showStrategies(); ($0.full, $0.pointed) = (true, at) }
        }
        add("\(t)-1y") { open($0); $0.range = 1 }
        add("\(t)-max") { open($0); $0.range = 3 }
        // The panel at every size: listing, searching, and explaining one.
        let ids = (try? home.result(t))?.thisYear.map(\.id) ?? []
        for (size, w, h) in [("", 1280.0, 860.0), ("-small", 900, 640), ("-least", 851, 1067), ("-tiled", 566, 1067), ("-narrow", 418, 1067), ("-wide", 1900, 1000)] {
            add("\(t)\(size)-panel", w, h) { open($0); $0.showStrategies() }
            add("\(t)\(size)-search", w, h) { open($0); $0.showStrategies(); $0.find = ">holding drop<30" }
            add("\(t)\(size)-one", w, h) { open($0); $0.showStrategies(); $0.selected = ids.first }
        }
        // A setting of your own, made from the tested line, since no engine runs here. And the monthly plan.
        let mix = { (m: Model, id: String) in
            guard let s = m.result?.strategies.first(where: { $0.id == id }), let h = m.result?.hold.balance else { return }
            m.selected = id
            m.pretend(s, s.sliders.map { $0.start(.weeks) }, Attempt(id: 0, balance: zip(s.balance, h).map { ($0 * $1).squareRoot() }, annual: 0.11, drop: -0.48, position: 0.42, recent: 0.09))
        }
        let saved = Plan(id: 0, years: 10, most: 30, paid: 120, worth: 489.6, low: -0.119, since: "2017-01-03", values: [])
        for (size, w, h) in [("", 1280.0, 860.0), ("-small", 900, 640), ("-tall", 1280, 2000), ("-narrow", 418, 1400)] { add("\(t)\(size)-yours", w, h) { open($0); $0.showStrategies(); mix($0, "breakout") } }
        add("\(t)-plan", 1280, 1500) { open($0); $0.horizon = .longer; $0.showStrategies(); $0.pretend(plan: saved) }
        for id in ids.dropFirst(4).prefix(1) { add("\(t)-pointed") { open($0); $0.showStrategies(); ($0.pointed, $0.marks) = (0.6, id) } }
        add("\(t)-search-half") { open($0); $0.showStrategies(); $0.find = "breakout >" }
        add("\(t)-search-none") { open($0); $0.showStrategies(); $0.find = ">500%" }
        for id in ids { add("\(t)-one-\(id)", 1280, 2000) { open($0); $0.showStrategies(); $0.selected = id } }
        add("\(t)-words", 1280, 2400) { m in
            open(m)
            m.showStrategies()
            m.selected = "breakout"
            for (card, key) in [("does", "breakout"), ("here", "test"), ("here", "drop")] { m.open["word/breakout/\(card)/\(key)"] = true }
        }
        add("\(t)-help") { open($0); $0.showStrategies(); $0.open["help/rank"] = true }
        // One you wrote yourself, with no guide, and a ticker where nothing could be tested.
        if let mine = made(home, t, "mine", { $0["strategies"] = ($0["strategies"] as? [[String: Any]] ?? []).prefix(1).map { $0.merging(["id": "my_idea", "name": "My idea"]) { $1 } } }) {
            add("\(t)-mine", 1280, 2000, home: mine) { open($0); $0.showStrategies(); $0.selected = "my_idea" }
            add("\(t)-only", home: mine) { open($0); $0.showStrategies() }
        }
        if let none = made(home, t, "none", { $0["strategies"] = [[String: Any]](); $0["failed"] = ["breakout": "Not enough price history to test it.", "my_idea": "It asked for a column that isn't there."] }) {
            add("\(t)-none", home: none) { open($0); $0.showStrategies() }
        }
        add("\(t)-panel-full") { open($0); $0.showStrategies(); $0.full = true }
        add("\(t)-small", 900, 640, open)
        add("\(t)-small-full", 900, 640) { open($0); $0.full = true }
        // The whole page, as if the window were as tall as it.
        add("\(t)-tall", 1280, 2000, open)
        add("\(t)-small-tall", 900, 2000, open)
        // macOS can squeeze the window far below its smallest size.
        add("\(t)-tiled", 566, 1700, open)
        add("\(t)-tiled-full", 566, 1067) { open($0); $0.full = true }
        add("\(t)-narrow", 418, 1067, open)
        // Every question and explanation, on one tall page.
        add("\(t)-open", 1280, 3000) { m in
            open(m)
            m.horizon = .longer
            guard let r = m.result else { return }
            for q in questions(r, range: m.range, horizon: m.horizon, today: r.through) {
                m.open["longer/\(q.id.rawValue)"] = true
                for x in q.metrics { m.open["help/\(x.name)"] = true }
            }
        }
    }

    if comparing || only == nil {
        if comparing { states = [] }
        compareShots(home) { add($0, $1, $2, home: $3, $4) }
    }
    if watching || only == nil {
        if watching { states = [] }
        watchShots(home) { add($0, $1, $2, home: $3, $4) }
    }
    if mixing || only == nil {
        if mixing { states = [] }
        mixShots(home) { add($0, $1, $2, home: $3, $4) }
    }

    try? FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
    window.makeKeyAndOrderFront(nil)
    Task {
        for (name, w, h, model) in states where named.isEmpty || named.contains(where: { name.hasSuffix("-\($0)") }) {
            let view = hosting(model)
            // In a box, since the window itself can't be taller than the screen.
            let box = NSView()
            window.contentView = box
            window.setContentSize(.init(width: w, height: min(h, 860)))
            view.frame = .init(x: 0, y: 0, width: w, height: h)
            box.addSubview(view)
            try? await Task.sleep(for: .milliseconds(400))
            guard let image = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
            view.cacheDisplay(in: view.bounds, to: image)
            do { try image.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(folder)/\(name).png")) } catch { print(error); exit(1) }
            print("\(folder)/\(name).png \(Int(view.bounds.width))x\(Int(view.bounds.height))")
        }
        exit(0)
    }
}

/// The comparison, from replies saved in ARGUS_HOME/compare-shots: 2.json, 3.json, 4.json, 6.json, 8.json, and 4-own.json for one with no rates. Each is the bare reply.
private func compareShots(_ home: Home, _ add: (String, Double, Double, Home, (Model) -> Void) -> Void) {
    let read = { (name: String) in (try? Data(contentsOf: home.url.appendingPathComponent("compare-shots/\(name).json"))).flatMap { try? JSONDecoder().decode(Compared.self, from: $0) } }
    let names = { (r: Compared) in r.tickers.map { ($0.ticker, $0.name) } }
    let widths = [(1900.0, 1000.0, 1900.0), (1280, 860, 2100), (900, 640, 2400), (566, 1067, 3100), (418, 1067, 3300)]
    let ticker = (try? home.index())?.tickers.map(\.ticker).first { (try? home.result($0)) != nil }
    for (w, h, tall) in widths {
        let size = Int(w)
        if let ticker { add("compare-ticker-\(size)", w, h, home) { $0.open(Found(ticker: ticker, name: ticker)) } }
        for n in ["2", "3", "4"] {
            guard let r = read(n) else { continue }
            let page = { (m: Model) in m.page = .compare; m.comparing.pretend(names(r), reply: r) }
            add("compare-\(n)-\(size)-page", w, h, home, page)
            add("compare-\(n)-\(size)-tall", w, tall, home, page)
            add("compare-\(n)-\(size)-panel", w, h, home) { page($0); $0.comparing.panel = true }
            add("compare-\(n)-\(size)-one", w, max(h, 1100), home) { page($0); ($0.comparing.panel, $0.comparing.strategy) = (true, r.grid?.strategies.first?.id) }
            if n != "4" {
                add("compare-\(n)-\(size)-add", w, h, home) { m in
                    page(m)
                    m.comparing.open()
                }
            }
        }
        for n in ["6", "8"] {
            guard let r = read(n) else { continue }
            add("compare-\(n)-\(size)-tall", w, tall, home) { $0.page = .compare; $0.comparing.pretend(names(r), reply: r) }
        }
        if let r = read("8") {
            add("compare-8-\(size)-help", w, tall, home) { m in
                m.page = .compare
                m.comparing.pretend(names(r), reply: r)
                (m.comparing.rankedBy, m.open["help/compare-rank"]) = ("momentum", true)
            }
        }
        if let r = read("3") {
            let page = { (m: Model) in m.page = .compare; m.comparing.pretend(names(r), reply: r) }
            add("compare-help-\(size)", w, tall + 1500, home) { m in
                page(m)
                for row in r.rows { m.open["help/compare-\(row.name)"] = true }
                (m.open["help/compare-together"], m.open["help/compare-grid"], m.comparing.panel) = (true, true, size > 900)
            }
            add("compare-testing-\(size)", w, h, home) { $0.page = .compare; $0.comparing.pretend(names(r), testing: .init(ticker: "1155.KL", at: 1, of: 2, line: "Testing Breakout (3 of 9)")) }
            add("compare-testing-old-\(size)", w, h, home) { $0.page = .compare; $0.comparing.pretend(names(r), reply: r, testing: .init(ticker: "SPY", at: 1, of: 1, line: "Fetching prices")) }
            add("compare-loading-\(size)", w, h, home) { $0.page = .compare; $0.comparing.pretend(names(r), loading: true) }
            add("compare-trouble-\(size)", w, h, home) { $0.page = .compare; $0.comparing.pretend(names(r), trouble: "The comparison stopped before it answered.", leftOut: ["MU was left out: Yahoo has no daily prices for MU."]) }
            add("compare-single-\(size)", w, h, home) { $0.page = .compare; $0.comparing.pretend(Array(names(r).prefix(1)), leftOut: ["Stopped. 1155.KL and SPY were left out, because they weren't tested."]) }
            add("compare-typed-\(size)", w, h, home) { m in
                page(m)
                m.comparing.open()
                m.comparing.words = "may"
                m.comparing.pretend(found: [Found(ticker: "MAY", name: "A made-up match with a very long name that goes on and on", exchange: "NYSE"), Found(ticker: "MA", name: "Mastercard Incorporated", exchange: "NYSE")])
            }
        }
        if let r = read("4-own") { add("compare-offline-\(size)", w, tall, home) { $0.page = .compare; $0.comparing.pretend(names(r), reply: r) } }
    }
}

/// Watchlists, all made up. The Save card goes over ARGUS_HOME/compare-shots/3.json.
private func watchShots(_ home: Home, _ add: (String, Double, Double, Home, (Model) -> Void) -> Void) {
    let reply = (try? Data(contentsOf: home.url.appendingPathComponent("compare-shots/3.json"))).flatMap { try? JSONDecoder().decode(Compared.self, from: $0) }
    let made = { (id: String, name: String, tickers: [String]) in Watchlist(id: id, name: name, tickers: tickers, currency: "MYR") }
    let few = [made("1", "Banks", ["1155.KL", "U11.SI"]), made("2", "Maybe", ["NVDA", "1155.KL", "SPY"]), made("3", "Oil and gold", ["USO", "GLD"])]
    let many = [made("4", "Everything I might buy one day, or never", ["NVDA", "1155.KL", "SPY", "U11.SI", "AAPL", "TSLA", "HOGS.L", "^GSPC"])] + few
        + [made("5", "Chips and the companies that make them", ["NVDA", "MU"]), made("6", "Farm", ["ZS=F", "BZ=F", "MP"])]
    for (w, h) in [(1900.0, 1000.0), (1280, 860), (900, 640), (566, 1067), (418, 1067)] {
        let size = Int(w)
        func first(_ name: String, _ lists: [Watchlist], _ notice: String?, _ renaming: String?, _ asking: String?) {
            add("watch-\(name)-\(size)", w, h, home) { $0.watching.pretend(lists, notice: notice, renaming: renaming, asking: asking) }
        }
        first("home", few, nil, nil, nil)
        first("many", many, nil, nil, nil)
        first("rename", many, nil, "4", nil)
        first("delete", many, nil, nil, "4")
        add("watch-taken-\(size)", w, h, home) { $0.watching.pretend(many, renaming: "4", tileRefusal: "You already have a watchlist called \"Chips and the companies that make them\".") }
        first("damaged", few, "Your watchlists file was damaged, so Argus kept it as watchlists.damaged-2026-12-26-143005.json and started a new one with the 3 lists it could still read.", nil, nil)
        guard let reply else { continue }
        let names = reply.tickers.map { ($0.ticker, $0.name) }
        func card(_ name: String, _ list: Watchlist?, _ typed: String, _ refusal: String?) {
            add("watch-\(name)-\(size)", w, h, home) { m in
                m.page = .compare
                m.comparing.pretend(names, reply: reply)
                m.watching.pretend(list.map { [$0] } ?? few)
                m.comparing.list = list?.id
                m.watching.pretend(card: typed, refusal: refusal)
            }
        }
        card("save", nil, "", nil)
        card("refused", nil, "banks", "You already have a watchlist called \"Banks\".")
        card("update", made("4", many[0].name, names.map(\.0) + ["TSLA"]), "", nil)
    }
}

/// Mixes over ARGUS_HOME/compare-shots/2.json, 3.json and 4.json. The figures are made up from each reply's own lines, as the engine's example is laid out.
private func mixShots(_ home: Home, _ add: (String, Double, Double, Home, (Model) -> Void) -> Void) {
    let read = { (name: String) in (try? Data(contentsOf: home.url.appendingPathComponent("compare-shots/\(name).json"))).flatMap { try? JSONDecoder().decode(Compared.self, from: $0) } }
    func made(_ r: Compared, _ weights: [Int], from start: Int = 0, note: String? = nil) -> Mixed {
        let lines = r.tickers.map { t in (t.line ?? []).dropFirst(start) }.map { l in l.map { $0 / (l.first ?? 1) * 100 } }
        let dates = Array(r.dates.dropFirst(start)), years = Double(daysBetween(dates[0], r.to) ?? 365) / 365.25
        let figures = { (l: [Double]) -> (growth: Double, annual: Double, drop: Double) in
            var top = 0.0, drop = 0.0
            for v in l { top = max(top, v); drop = min(drop, v / top - 1) }
            let all = (l.last ?? 100) / 100
            return (all - 1, pow(all, 1 / years) - 1, drop)
        }
        let line = dates.indices.map { i in zip(lines, weights).reduce(0) { $0 + $1.0[i] * Double($1.1) / 100 } }
        let parts = zip(r.tickers, lines).map { t, l in let f = figures(l); return Mixed.Part(ticker: t.ticker, line: l, growth: f.growth, annual: f.annual, drop: f.drop) }
        let ends = zip(lines, weights).map { ($0.last ?? 0) * Double($1) }, all = ends.reduce(0, +), f = figures(line)
        return Mixed(from: dates[0], to: r.to, note: note, dates: dates, currency: r.currency, converted: r.converted, tickers: parts, line: line,
                     growth: f.growth, annual: f.annual, drop: f.drop, today: ends.map { $0 / all }, resets: 5, cost: 0.0004)
    }
    for (w, h) in [(1900.0, 1000.0), (1280, 860), (900, 640), (566, 1067), (418, 1067)] {
        let size = Int(w)
        func page(_ name: String, _ r: Compared, _ weights: [Int], tall: Double? = nil, _ set: @escaping (Model, Watchlist.Mix) -> Void) {
            add("mix-\(name)-\(size)", w, tall ?? h, home) { m in
                m.page = .compare
                m.comparing.pretend(r.tickers.map { ($0.ticker, $0.name) }, reply: r)
                set(m, Watchlist.Mix(weights: weights, strategy: "hold", reset: true))
            }
        }
        for (n, weights) in [("2", [60, 40]), ("3", [35, 35, 30]), ("4", [40, 30, 20, 10])] {
            guard let r = read(n), r.tickers.count == weights.count else { continue }
            page(n, r, weights) { $0.comparing.pretend(mix: $1, answer: made(r, weights)) }
        }
        guard let r = read("3") else { continue }
        let weights = [35, 35, 30], late = made(r, weights, from: r.dates.count / 3, note: "Starts later, when \(r.tickers[1].ticker)'s Momentum test does.")
        page("late", r, weights) { m, mix in m.comparing.pretend(mix: .init(weights: mix.weights, strategy: "momentum", reset: false), answer: late) }
        // Tall enough for the "?" and what's behind it.
        page("help", r, weights, tall: 1500) { m, mix in
            m.comparing.pretend(mix: mix, answer: made(r, weights))
            m.open["help/compare-mix"] = true
        }
        page("loading", r, weights) { $0.comparing.pretend(mix: $1, waiting: true) }
        page("waiting", r, weights) { $0.comparing.pretend(mix: $1, answer: made(r, [60, 20, 20]), waiting: true) }
        page("trouble", r, weights) { m, mix in m.comparing.pretend(mix: .init(weights: mix.weights, strategy: "momentum", reset: true), trouble: "\(r.tickers[0].ticker) wasn't tested with Momentum.") }
    }
}

/// A copy of a ticker's result with something changed, in a folder of its own.
private func made(_ home: Home, _ ticker: String, _ name: String, _ change: (inout [String: Any]) -> Void) -> Home? {
    let out = FileManager.default.temporaryDirectory.appendingPathComponent("argus-shots/\(ticker)-\(name)"), path = "tickers/\(ticker)/result.json"
    guard let data = try? Data(contentsOf: home.url.appendingPathComponent(path)), var all = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
    change(&all)
    do {
        try FileManager.default.createDirectory(at: out.appendingPathComponent("tickers/\(ticker)"), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: all).write(to: out.appendingPathComponent(path))
        try Data(contentsOf: home.url.appendingPathComponent("tickers/index.json")).write(to: out.appendingPathComponent("tickers/index.json"))
    } catch { return nil }
    return Home(out)
}
