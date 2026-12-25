import Foundation

public struct Measures: Decodable, Sendable { public var risk, money, annual, drop: Double }
public struct Decision: Decodable, Sendable { public let decided, reason: String; public let position: Double }
public struct Window: Decodable, Sendable { public let setting: String }

public enum Verdict: String, Decodable, Sendable {
    case beats, maybe = "maybe luck", no = "no better"
    public var word: String {
        switch self { case .beats: "Better for the risk"; case .maybe: "Better for the risk, could be luck"; case .no: "No better" }
    }
}

public struct Strategy: Decodable, Sendable, Identifiable {
    public var id: String
    public let name, description: String
    public let balance: [Double]
    public var measures: Measures
    public let luck, promised: Double?
    public let verdict: Verdict
    public let now: Decision
    public let windows: [Window]
}

public struct Hold: Decodable, Sendable { public let balance: [Double]; public let measures: Measures }

/// The whole price history. `start` is the price where the strategies' test begins.
public struct Price: Decodable, Sendable { public let dates: [String]; public let close: [Double]; public let start: Double }

/// One ticker's result.json.
public struct TickerResult: Decodable, Sendable {
    public let format: Int
    public let ticker, name, currency, from, through, ran: String
    public let years: Double
    public let notes, dates: [String]
    public let price: Price
    public let hold: Hold
    public var strategies: [Strategy]
    public let failed: [String: String]
    /// Every list is as long as the dates, so nothing drawn from it can run off the end.
    var whole: Bool {
        let n = dates.count
        return n > 1 && price.dates.count == price.close.count && price.dates.count >= n && price.dates.suffix(n).first == dates.first && price.start > 0 && hold.balance.count == n && strategies.allSatisfy { $0.balance.count == n }
    }
}

public struct Listed: Decodable, Sendable { public let ticker, name: String; public let beats: Int }
public struct Tally: Decodable, Sendable { public let tested, lucky: Int; public let expected: Double }
public struct Index: Decodable, Sendable { public let tickers: [Listed]; public let tally: Tally }

/// Where the engine keeps things.
public struct Home: Sendable {
    public let url: URL
    public init(_ url: URL) { self.url = url }
    public static var standard: Home {
        if let custom = ProcessInfo.processInfo.environment["ARGUS_HOME"], !custom.isEmpty { return Home(URL(fileURLWithPath: custom)) }
        return Home(URL.applicationSupportDirectory.appendingPathComponent("Argus"))
    }
    public struct Refused: Error {}

    private func read<T: Decodable>(_ path: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url.appendingPathComponent(path)))
    }

    /// Nil when nothing has been tested yet.
    public func index() throws -> Index? {
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("tickers/index.json").path) else { return nil }
        return try read("tickers/index.json")
    }

    /// The last tested first, by when each result was saved.
    public func recent(_ all: [Listed]) -> [Listed] {
        let dated = all.map { t in (t, (try? FileManager.default.attributesOfItem(atPath: url.appendingPathComponent("tickers/\(t.ticker)/result.json").path))?[.modificationDate] as? Date ?? .distantPast) }
        return dated.sorted { $0.1 > $1.1 }.map(\.0)
    }

    public func result(_ ticker: String) throws -> TickerResult {
        guard !ticker.contains("/"), !ticker.hasPrefix(".") else { throw Refused() }
        let found: TickerResult = try read("tickers/\(ticker)/result.json")
        guard found.format == 2, found.whole else { throw Refused() }
        return found
    }
}
