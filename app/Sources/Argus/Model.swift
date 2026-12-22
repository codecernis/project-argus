import ArgusCore
import SwiftUI

final class Model: ObservableObject {
    @Published private(set) var index: Index?
    @Published private(set) var result: TickerResult?
    @Published var selected = ""
    @Published var typed = ""
    /// The engine's last printed line while it runs, otherwise nil.
    @Published var running: String?
    @Published var trouble: String?

    let home: Home
    private let engine = Engine()
    private var stopped = false

    init(home: Home) {
        self.home = home
        reload()
    }

    /// Reads the files again. What can't be read leaves the screen as it was.
    private func reload(showing wanted: String? = nil) {
        do { index = try home.index() } catch { trouble = "The list of tested tickers couldn't be read."; return }
        let listed = index?.tickers.map(\.ticker) ?? []
        if let shown = result?.ticker, !listed.contains(shown) { result = nil }
        if let wanted, listed.contains(wanted) { open(wanted) } else if let now = result?.ticker ?? listed.first { open(now) }
    }

    func open(_ ticker: String) {
        do {
            let found = try home.result(ticker)
            // Another ticker starts on its own best; the same one keeps what was picked.
            if found.ticker != result?.ticker || !found.strategies.contains(where: { $0.id == selected }) { selected = ranked(found.strategies).first?.id ?? "" }
            result = found
            if running == nil { trouble = nil }
        } catch {
            trouble = "The results for \(ticker) can't be read. Test it again."
        }
    }

    func test(_ ticker: String? = nil) {
        let ticker = clean(ticker ?? typed)
        guard !ticker.isEmpty else { return }
        start(["run", ticker]) { [self] in
            typed = ""
            reload(showing: ticker)
        }
    }

    func remove(_ ticker: String) { start(["remove", ticker]) { [self] in reload() } }

    private func start(_ arguments: [String], done: @escaping () -> Void) {
        guard running == nil else { return }
        running = "Starting"
        trouble = nil
        stopped = false
        Task {
            var last = ""
            do {
                let code = try await engine.run(arguments) { last = $0; running = $0 }
                running = nil
                if stopped { return }
                if code == 0 { done() } else { trouble = last.isEmpty ? "The engine stopped without saying why." : last }
            } catch let missing as Engine.Missing {
                running = nil
                trouble = "The engine isn't \(missing.path.isEmpty ? "set" : "at \(missing.path)"). Build Argus again with scripts/build-app."
            } catch {
                running = nil
                trouble = "The engine couldn't start: \(error.localizedDescription)"
            }
        }
    }

    func stop() { stopped = true; engine.stop() }
}
