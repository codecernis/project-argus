import Foundation

public struct Measures: Decodable, Sendable { public var risk, money, annual, drop: Double }
public struct Decision: Decodable, Sendable { public let decided, reason: String; public let position: Double }
public struct Window: Decodable, Sendable { public let setting: String }

public enum Verdict: String, Decodable, Sendable {
    case beats, maybe = "maybe luck", no = "no better"
    public var word: String {
        switch self { case .beats: "Less bumpy for what it made, and unlikely to be luck"; case .maybe: "Less bumpy for what it made, but could be luck"; case .no: "Not less bumpy for what it made" }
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
    /// Its yearly return over the last five years. Nil if the test is shorter.
    public var recent: Double? = nil
    /// What can be dragged. None for one with nothing to choose.
    public var sliders: [Slider] = []
    public var order: String = ""
}

public struct Hold: Decodable, Sendable { public var balance: [Double]; public var measures: Measures; public var recent: Double? }

/// The whole price history.
public struct Price: Decodable, Sendable { public let dates: [String]; public let close: [Double] }

/// The worst fall over a stretch, with no dates if it never fell and no way back if it's still down. `jump` is a day in it that may be a mistake.
public struct Ride: Decodable, Sendable { public var drop: Double; public var top, bottom, back, jump: String?; public var swing: Double? }
/// A date range, from the day of the price history its chart starts on.
public struct Stretch: Decodable, Sendable { public var id: String; public var from: Int; public var change: Double; public var ride: Ride }

public struct Lately: Decodable, Sendable {
    public var close, month, average50, average200, move20, moveYear: Double
    /// One month in ten was worse, over 5 years.
    public var badMonth: Double
    public var volume: Double?
    public var low, high: Double
    enum CodingKeys: String, CodingKey { case close, month, average50 = "average_50", average200 = "average_200", move20 = "move_20", moveYear = "move_year", badMonth = "bad_month", volume, low, high }
}

/// What Yahoo says about a company or fund. Anything can be missing.
public struct Company: Decodable, Sendable {
    public struct Year: Decodable, Sendable { public var end: String; public var sales, profit, pe: Double?; public var loss: Bool }
    public struct Next: Decodable, Sendable { public var date: String; public var estimate: Bool }
    /// How the number of shares has changed since a year's end.
    public struct Shares: Decodable, Sendable { public var since: String; public var change: Double }
    /// The newest results, and the same months a year before.
    public struct Quarter: Decodable, Sendable { public var end: String; public var sales, before: Double; public var months: Int? }
    public struct Holding: Decodable, Sendable { public var name: String; public var share: Double }
    public var date: String
    public var currency, reportsIn, sector, industry, category, about, spareTo: String?
    public var size, pe, debt, spare, cash, yield, payout, fee: Double?
    public var shares: Shares?
    public var quarter: Quarter?
    public var holdings: [Holding]?
    public var loss, bank: Bool
    public var next: Next?
    /// Newest first.
    public var years: [Year]
    enum CodingKeys: String, CodingKey { case date, currency, reportsIn = "reports_in", sector, industry, category, about, size, pe, debt, spare, spareTo = "spare_to", cash, shares, quarter, holdings, yield, payout, fee, loss, bank, next, years }
}

/// One ticker's result.json.
public struct TickerResult: Decodable, Sendable {
    public let format: Int
    public let ticker, name: String
    public var kind, currency: String
    public let from, through, ran: String
    public let years: Double
    public let notes, dates: [String]
    public let price: Price
    public var lately: Lately
    /// YTD, 1Y, 5Y and Max.
    public var ranges: [Stretch]
    public var company: Company?
    public let hold: Hold
    public var strategies: [Strategy]
    public let failed: [String: String]
    /// Every list is as long as the dates, so nothing drawn from it can run off the end.
    var whole: Bool {
        let n = dates.count
        return n > 1 && price.dates.count == price.close.count && price.dates.count >= n && price.dates.suffix(n).first == dates.first && hold.balance.count == n && ranges.map(\.id) == ["YTD", "1Y", "5Y", "Max"] && ranges.allSatisfy { (0..<price.close.count).contains($0.from) } && strategies.allSatisfy { $0.balance.count == n }
    }
}

public struct Listed: Decodable, Sendable { public let ticker, name: String; public let beats: Int }
public struct Tally: Decodable, Sendable { public let tested, lucky: Int; public let expected: Double
    /// The share of random timings a win had to beat. Older lists don't say, and used 95%.
    public var bar: Double? = nil
}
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
        guard found.format == 4, found.whole else { throw Refused() }
        return found
    }
}
