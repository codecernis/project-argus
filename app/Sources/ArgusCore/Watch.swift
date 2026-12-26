import Foundation

/// One saved set of tickers, as `watchlists.json` has it. Only what was chosen, never results.
public struct Watchlist: Codable, Sendable, Equatable, Identifiable {
    /// How it was split, which the app carries along untouched.
    public struct Mix: Codable, Sendable, Equatable {
        public var weights: [Int]
        public var strategy: String
        public var reset: Bool
        public init(weights: [Int], strategy: String, reset: Bool) { (self.weights, self.strategy, self.reset) = (weights, strategy, reset) }
    }
    public let id: String
    public var name: String
    public var tickers: [String]
    public var currency: String
    public var mix: Mix?
    public init(id: String, name: String, tickers: [String], currency: String, mix: Mix? = nil) { (self.id, self.name, self.tickers, self.currency, self.mix) = (id, name, tickers, currency, mix) }

    /// Whether this is still what's saved. The order doesn't matter, only what's in it. A mix that was never opened counts as unchanged.
    public func holds(_ tickers: [String], in currency: String, mix: Mix? = nil) -> Bool {
        currency == self.currency && Set(tickers) == Set(self.tickers) && (mix == nil || same(mix!, for: tickers))
    }

    /// Whether a split of these tickers is the saved one, ticker by ticker.
    private func same(_ other: Mix, for tickers: [String]) -> Bool {
        guard let mine = mix, mine.strategy == other.strategy, mine.reset == other.reset else { return false }
        return Dictionary(zip(self.tickers, mine.weights)) { a, _ in a } == Dictionary(zip(tickers, other.weights)) { a, _ in a }
    }

    /// Saving over this one. A mix that was opened goes with its own order of tickers. Otherwise the saved weights go by the list's order, so the same tickers keep both.
    public func updated(tickers: [String], currency: String, mix: Mix? = nil) -> WatchCommand {
        if let mix { return .save(id: id, name: name, tickers: tickers, currency: currency, mix: mix) }
        let same = Set(tickers) == Set(self.tickers)
        return .save(id: id, name: name, tickers: same ? self.tickers : tickers, currency: currency, mix: same ? self.mix : nil)
    }

    /// What updating it would change, so a ticker that was only left out isn't lost without a word.
    public func change(to tickers: [String], in currency: String, mix: Mix? = nil) -> String? {
        let words = { (all: [String]) in all.formatted(.list(type: .and).locale(Locale(identifier: "en_GB"))) }
        let new = tickers.filter { !self.tickers.contains($0) }, gone = self.tickers.filter { !tickers.contains($0) }
        let split: String? = if let mix { self.mix == nil ? "Adds the mix." : same(mix, for: tickers) ? nil : "Changes the mix." }
            else { self.mix != nil && !(new.isEmpty && gone.isEmpty) ? "Loses the mix." : nil }
        let said = [gone.isEmpty ? nil : "Takes out \(words(gone)).", new.isEmpty ? nil : "Adds \(words(new)).", currency == self.currency ? nil : "Changes it to \(currency).", split].compactMap(\.self)
        return said.isEmpty ? nil : said.joined(separator: " ")
    }

    /// For VoiceOver.
    public var spoken: String { "\(name). \(tickers.joined(separator: ", ")). In \(currency)" }
}

/// What the app asks `argus watch`. The engine is the only one that writes the file.
public enum WatchCommand: Sendable, Equatable {
    case save(id: String?, name: String, tickers: [String], currency: String, mix: Watchlist.Mix?)
    case rename(id: String, name: String)
    case delete(id: String)
    case check

    public var arguments: [String] {
        let (verb, fields): (String, [String: any Encodable]) = switch self {
        case let .save(id, name, tickers, currency, mix): ("save", ["id": id, "name": name, "tickers": tickers, "currency": currency, "mix": mix])
        case let .rename(id, name): ("rename", ["id": id, "name": name])
        case let .delete(id): ("delete", ["id": id])
        case .check: ("check", [:])
        }
        let write = JSONEncoder()
        write.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = (try? write.encode(Fields(all: fields))) ?? Data("{}".utf8)
        return ["watch", verb, String(decoding: data, as: UTF8.self)]
    }

    /// An object whose nils are written as null.
    private struct Fields: Encodable {
        let all: [String: any Encodable]
        struct Key: CodingKey {
            let stringValue: String
            var intValue: Int? { nil }
            init(stringValue: String) { self.stringValue = stringValue }
            init?(intValue: Int) { nil }
        }
        func encode(to encoder: any Encoder) throws {
            var out = encoder.container(keyedBy: Key.self)
            for (name, value) in all { try value.encode(to: out.superEncoder(forKey: Key(stringValue: name))) }
        }
    }
}

/// A long name cut to fit a button or a question, with the cut shown.
public func shortened(_ name: String, to most: Int) -> String {
    name.count <= most ? name : name.prefix(most - 1).trimmingCharacters(in: .whitespaces) + "…"
}

extension Home {
    /// The newest first. None when nothing has been saved, and it throws when the file can't be read.
    public func watchlists() throws -> [Watchlist] {
        struct File: Decodable { let lists: [Watchlist] }
        do {
            return try JSONDecoder().decode(File.self, from: Data(contentsOf: url.appendingPathComponent("watchlists.json"))).lists
        } catch CocoaError.fileReadNoSuchFile {
            return []
        }
    }
}
