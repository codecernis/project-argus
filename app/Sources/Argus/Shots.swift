import AppKit
import ArgusCore
import SwiftUI

/// `Argus --shots FOLDER [TICKER,TICKER] [NAME,NAME]`: draws set-up states to PNG files and quits. With names, only the ones that end in them. It runs no engine,
/// and draws the window's own view, so it needs no screen recording permission.
func takeShots(_ window: NSWindow, into folder: String, only: String?, named: [String] = []) {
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
            add("\(t)-small-label-\(name)", 900, 640) { open($0); ($0.tab, $0.pointed) = (.strategies, at) }
            add("\(t)-one-label-\(name)", 851, 1067) { open($0); ($0.tab, $0.selected, $0.pointed) = (.strategies, $0.result?.strategies.last?.id, at) }
            add("\(t)-full-label-\(name)", 900, 640) { open($0); $0.tab = .strategies; ($0.full, $0.pointed) = (true, at) }
        }
        add("\(t)-1y") { open($0); $0.range = 1 }
        add("\(t)-max") { open($0); $0.range = 3 }
        add("\(t)-strategies") { open($0); $0.tab = .strategies }
        add("\(t)-one") { open($0); ($0.tab, $0.selected) = (.strategies, $0.result?.strategies.last?.id) }
        add("\(t)-hidden") { open($0); ($0.tab, $0.hidden) = (.strategies, true) }
        // The cards under each strategy, on one tall page.
        let ids = (try? home.result(t))?.strategies.map(\.id) ?? []
        for id in ids { add("\(t)-one-\(id)", 1280, 2000) { open($0); ($0.tab, $0.selected) = (.strategies, id) } }
        add("\(t)-small-cards", 900, 2000) { open($0); ($0.tab, $0.selected) = (.strategies, ids.first) }
        add("\(t)-tiled-cards", 566, 2400) { open($0); ($0.tab, $0.selected) = (.strategies, ids.first) }
        add("\(t)-words", 1280, 2400) { m in
            open(m)
            (m.tab, m.selected) = (.strategies, ids.first)
            for (card, key) in [("does", "breakout"), ("here", "test"), ("here", "drop")] { m.open["word/\(ids.first ?? "")/\(card)/\(key)"] = true }
        }
        // One you wrote yourself, with no guide, and a ticker where nothing could be tested.
        if let mine = made(home, t, "mine", { $0["strategies"] = ($0["strategies"] as? [[String: Any]] ?? []).prefix(1).map { $0.merging(["id": "my_idea", "name": "My idea"]) { $1 } } }) {
            add("\(t)-mine", 1280, 2000, home: mine) { open($0); ($0.tab, $0.selected) = (.strategies, "my_idea") }
        }
        if let none = made(home, t, "none", { $0["strategies"] = [[String: Any]](); $0["failed"] = ["breakout": "Not enough price history to test it.", "my_idea": "It asked for a column that isn't there."] }) {
            add("\(t)-none", 1280, 1200, home: none) { open($0); $0.tab = .strategies }
        }
        add("\(t)-strategies-full") { open($0); $0.tab = .strategies; $0.full = true }
        add("\(t)-list") { open($0); $0.tab = .strategies; $0.listing = true }
        add("\(t)-small-list", 900, 640) { open($0); ($0.tab, $0.selected) = (.strategies, $0.result?.strategies.last?.id); $0.listing = true }
        add("\(t)-tiled-list", 566, 1067) { open($0); $0.tab = .strategies; $0.listing = true }
        add("\(t)-full-list", 900, 640) { open($0); $0.tab = .strategies; ($0.full, $0.listing) = (true, true) }
        add("\(t)-small", 900, 640, open)
        add("\(t)-small-full", 900, 640) { open($0); $0.full = true }
        // The whole page, as if the window were as tall as it.
        add("\(t)-tall", 1280, 2000, open)
        add("\(t)-small-tall", 900, 2000, open)
        add("\(t)-small-strategies", 900, 640) { open($0); $0.tab = .strategies }
        // The narrowest: every button is over the chart, and the window can be this small when restored.
        add("\(t)-small-one", 851, 1067) { open($0); ($0.tab, $0.selected) = (.strategies, $0.result?.strategies.last?.id) }
        // Tiled, the window can be far narrower than its smallest size.
        add("\(t)-tiled", 566, 1700, open)
        add("\(t)-tiled-strategies", 566, 1067) { open($0); $0.tab = .strategies }
        add("\(t)-tiled-stock", 566, 1067, open)
        add("\(t)-tiled-one", 566, 1700) { open($0); ($0.tab, $0.selected) = (.strategies, $0.result?.strategies.last?.id) }
        add("\(t)-tiled-label", 566, 1067) { open($0); ($0.tab, $0.pointed) = (.strategies, 0.5) }
        // As narrow as macOS has been seen to squeeze it.
        add("\(t)-narrow-stock", 418, 1067, open)
        add("\(t)-narrow-one", 418, 1067) { open($0); ($0.tab, $0.selected) = (.strategies, ids.first) }
        add("\(t)-narrow-list", 418, 1067) { open($0); $0.tab = .strategies; $0.listing = true }
        add("\(t)-tiled-full", 566, 1067) { open($0); $0.tab = .strategies; $0.full = true }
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
