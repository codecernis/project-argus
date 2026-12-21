import Foundation

public struct StrategyInfo: Decodable, Sendable, Equatable, Identifiable {
    public let id, number, name, kind, description: String
}

public struct AssetInfo: Decodable, Sendable, Equatable {
    public let ticker, name, through: String
}

public struct Index: Decodable, Sendable {
    public let engine, ran, fingerprint: String
    public let broken: [String: String]
    public let strategies: [StrategyInfo]
    public let assets: [AssetInfo]
}

public struct Decision: Decodable, Sendable { public let decided, reason: String; public let position: Double }

/// The engine's own sums, used to check ours.
public struct Measured: Decodable, Sendable { public let risk, money, annual, drop, invested: Double; public let trades: Int }

/// Point N is the open of day N: the balance so far, what's held from there, and why.
public struct Entry: Decodable, Sendable {
    public let balance, held: [Double]
    public let reasons: [String]
    public let reason: [Int]
    public let latest: Decision
    public let measures: Measured
    public let luck: Double?
}

public struct AssetResults: Decodable, Sendable {
    public let ticker, name, fingerprint: String
    public let days: Int
    public let dates: [String]
    public let price, hold: [Double]
    public let strategies: [String: Entry]
    public let failed: [String: String]
    public var last: Int { dates.count - 1 }
}

public struct Status: Decodable, Sendable {
    public let checked: String
    public let problems: [String: String]
}

/// Where the engine keeps things.
public struct Home: Sendable {
    public let url: URL
    public init(_ url: URL) { self.url = url }
    public static var standard: Home {
        if let custom = ProcessInfo.processInfo.environment["ARGUS_HOME"], !custom.isEmpty { return Home(URL(fileURLWithPath: custom)) }
        return Home(URL.applicationSupportDirectory.appendingPathComponent("Argus"))
    }
    private func read<T: Decodable>(_ path: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url.appendingPathComponent(path)))
    }
    public func index() throws -> Index { try read("results/index.json") }
    public func asset(_ ticker: String) throws -> AssetResults { try read("results/\(ticker).json") }
    public func status() throws -> Status { try read("prices/status.json") }
    public var log: URL { url.appendingPathComponent("engine.log") }
    public var hasResults: Bool { FileManager.default.fileExists(atPath: url.appendingPathComponent("results/index.json").path) }
}
