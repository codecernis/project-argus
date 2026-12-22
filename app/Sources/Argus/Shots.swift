import AppKit
import ArgusCore
import SwiftUI

/// `Argus --shots FOLDER`: draws set-up states to PNG files and quits. It runs no engine,
/// and draws the window's own view, so it needs no screen recording permission.
func takeShots(_ window: NSWindow, into folder: String) {
    let home = Home.standard
    let tickers = (try? home.index())?.tickers.map(\.ticker) ?? []
    var states: [(String, Double, Double, Model)] = []
    func add(_ name: String, _ w: Double = 1280, _ h: Double = 860, home: Home = home, _ set: (Model) -> Void = { _ in }) {
        let m = Model(home: home)
        set(m)
        states.append((name, w, h, m))
    }
    add("results-wide")
    add("results-narrow", 900, 700)
    for t in tickers.dropFirst() { add("ticker-\(t)") { $0.open(t) } }
    for t in tickers.dropFirst() { add("ticker-\(t)-narrow-tall", 900, 1100) { $0.open(t) } }
    add("empty", home: Home(URL(fileURLWithPath: "/nonexistent")))
    add("error", 900, 700) { $0.typed = "NVDAA"; $0.trouble = "Yahoo has no daily prices for NVDAA. Check the spelling, or it may have stopped trading." }
    add("running", 900, 700) { $0.typed = "BTC-USD"; $0.running = "Testing Argus forest on BTC-USD (5 of 6)" }

    try? FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
    window.makeKeyAndOrderFront(nil)
    Task {
        for (name, w, h, model) in states {
            let view = hosting(model)
            window.contentView = view
            window.setContentSize(.init(width: w, height: h))
            try? await Task.sleep(for: .milliseconds(900))
            guard let image = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
            view.cacheDisplay(in: view.bounds, to: image)
            do { try image.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(folder)/\(name).png")) } catch { print(error); exit(1) }
            print("\(folder)/\(name).png \(Int(view.bounds.width))x\(Int(view.bounds.height))")
        }
        exit(0)
    }
}
