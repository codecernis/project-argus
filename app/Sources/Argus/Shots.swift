import AppKit
import ArgusCore
import SwiftUI

/// `Argus --shots FOLDER [TICKER,TICKER] [NAME,NAME]`: draws set-up states to PNG files and quits. With names, only the ones that end in them. It runs no engine,
/// and draws the window's own view, so it needs no screen recording permission.
func takeShots(_ window: NSWindow, into folder: String, only: String?, named: [String] = []) {
    Motion.still = true
    let home = Home.standard, wanted = only?.split(separator: ",").map(String.init)
    let tickers = ((try? home.index())?.tickers.map(\.ticker) ?? []).filter { wanted?.contains($0) ?? true }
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
