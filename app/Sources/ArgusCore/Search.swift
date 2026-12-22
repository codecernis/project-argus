import Foundation

/// One ticker that can be opened.
public struct Found: Decodable, Sendable, Identifiable, Equatable {
    public let ticker, name, exchange, kind: String
    public var id: String { ticker }
    public init(ticker: String, name: String, exchange: String = "", kind: String = "") {
        (self.ticker, self.name, self.exchange, self.kind) = (ticker, name, exchange, kind)
    }
}

/// The first line `argus serve` prints.
public struct Menus: Decodable, Sendable {
    public let exchanges, kinds, unlisted: [String]
    public static let none = Menus(exchanges: ["All exchanges"], kinds: ["Everything"], unlisted: [])
}

public struct Question: Encodable, Equatable, Sendable {
    public var id: Int, words, exchange, kind: String
    public init(id: Int, words: String, exchange: String, kind: String) { (self.id, self.words, self.exchange, self.kind) = (id, words, exchange, kind) }
}

public struct Answer: Decodable, Sendable { public let id: Int; public let found: [Found]; public let trouble: String? }

/// Gold isn't on a stock exchange, so one menu gives way to the other.
public func settled(exchange: String, kind: String, menus: Menus, changed: Changed) -> (exchange: String, kind: String) {
    guard menus.unlisted.contains(kind), exchange != menus.exchanges[0] else { return (exchange, kind) }
    return changed == .kind ? (menus.exchanges[0], kind) : (exchange, "Shares")
}
public enum Changed: Sendable { case exchange, kind }
