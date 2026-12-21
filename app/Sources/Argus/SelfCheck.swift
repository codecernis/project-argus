import AppKit
import ArgusCore

/// `Argus --check`: the app's own sums against the engine's, for every strategy on every asset.
func checkSums(_ home: Home) -> Int32 {
    do {
        let index = try home.index()
        var worst = 0.0, count = 0
        for a in index.assets {
            let f = try home.asset(a.ticker)
            for e in f.strategies.values {
                let s = sums(e.balance, held: e.held, from: 0, to: f.last, days: f.days), m = e.measures
                for (x, y) in [(s.risk, m.risk), (s.annual, m.annual), (s.drop, m.drop), (s.invested, m.invested), (s.money / (1 + m.money), m.money / (1 + m.money)), (Double(s.trades), Double(m.trades))] { worst = max(worst, abs(x - y)) }
                count += 1
            }
        }
        print("\(count) results checked. Largest difference from the engine: \(worst)")
        return count > 0 && worst < 0.001 ? 0 : 1
    } catch {
        print("Couldn't read the results: \(error)")
        return 1
    }
}

/// `Argus --capture FOLDER`: draws each screen to a file, for looking at. Remembers nothing.
func capture(_ d: AppDelegate) {
    let folder = CommandLine.arguments.last!, m = d.model
    func size(_ w: Double, _ h: Double) { d.window.setContentSize(.init(width: w, height: h)) }
    func shoot(_ name: String) {
        let view = d.window.contentView!, image = view.bitmapImageRepForCachingDisplay(in: view.bounds)!
        view.cacheDisplay(in: view.bounds, to: image)
        try? image.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(folder)/\(name).png"))
    }
    // `--live` really refreshes, and shows the app before, during and after.
    if CommandLine.arguments.contains("--live") {
        Task {
            m.refreshIfNeeded()
            try? await Task.sleep(for: .milliseconds(1500))
            shoot("live-1-early")
            if CommandLine.arguments.contains("--quit-early") { try? await Task.sleep(for: .seconds(4)); print("quitting while", m.working ?? "idle"); NSApp.terminate(nil) }
            while m.working != nil { try? await Task.sleep(for: .milliseconds(200)) }
            try? await Task.sleep(for: .milliseconds(500))
            shoot("live-2-catalogue")
            m.page = .compare
            try? await Task.sleep(for: .milliseconds(500))
            shoot("live-3-compare")
            print("results:", m.index?.strategies.map(\.id) ?? [], "notices:", m.notes)
            exit(0)
        }
        return
    }
    let steps: [(String, () -> Void)] = [
        ("1-catalogue", {}),
        ("2-catalogue-narrow", { size(1000, 760); m.asset = "BTC-USD"; m.rank = .money }),
        ("3-compare", { size(1280, 860); m.asset = "SPY"; m.rank = .risk; m.page = .compare }),
        ("4-steady-risk-tall", { size(1000, 1300); m.asset = "QQQ"; m.open("steady_risk") }),
        ("5-one-picked", { size(1280, 860); for id in m.picks.ids where id != "steady_risk" { m.picks.toggle(id) } }),
        ("6-none-picked", { m.picks.toggle("steady_risk") }),
        ("7-drops-mid-replay", { m.open("argus_forest"); m.open("breakout"); m.rank = .drop; m.t = m.last / 2; m.hover = m.last / 3 }),
        ("8-one-year", { m.span = .one; m.asset = "USO"; m.rank = .money }),
        ("9-replaying", { m.span = .all; m.toggle() }),
    ]
    Task {
        for (name, step) in steps {
            if m.file != nil { step() }
            try? await Task.sleep(for: .milliseconds(900))
            shoot(name)
            print(name, m.file?.dates[m.t] ?? "no results")
            if m.file == nil { break }
        }
        exit(0)
    }
}
