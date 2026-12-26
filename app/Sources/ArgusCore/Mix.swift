import Foundation

/// The comparison's question with a mix on the end of it.
public struct MixAsk: Encodable, Sendable {
    public let id: Int, tickers: [String], currency, range: String
    public let mix: Watchlist.Mix
    public init(id: Int, tickers: [String], currency: String, range: String, mix: Watchlist.Mix) { (self.id, self.tickers, self.currency, self.range, self.mix) = (id, tickers, currency, range, mix) }
}

/// What splitting money between the tickers would have done. Every sum is the engine's.
public struct Mixed: Decodable, Sendable {
    /// One of them, just held over the same days.
    public struct Part: Decodable, Sendable {
        public var ticker: String
        public var line: [Double]
        public var growth: Double
        public var annual: Double?
        public var drop: Double
        public init(ticker: String, line: [Double], growth: Double, annual: Double?, drop: Double) { (self.ticker, self.line, self.growth, self.annual, self.drop) = (ticker, line, growth, annual, drop) }
    }
    public var from, to: String
    /// Whose test starts late, when that shortens it.
    public var note: String?
    public var dates: [String]
    public var currency: String
    public var converted: Bool
    public var tickers: [Part]
    public var line: [Double]
    public var growth: Double
    /// Nil under a year.
    public var annual: Double?
    public var drop: Double
    /// Each one's share of the money on the last day.
    public var today: [Double]
    public var resets: Int
    /// What the resets cost, as a share of the money.
    public var cost: Double
    /// Whether the strategy's timing stood out from luck on each. Nil for just holding, or where it traded too little to say.
    public var stood: [Bool?]?
    public init(from: String, to: String, note: String?, dates: [String], currency: String, converted: Bool, tickers: [Part], line: [Double], growth: Double, annual: Double?, drop: Double, today: [Double], resets: Int, cost: Double) {
        (self.from, self.to, self.note, self.dates, self.currency, self.converted, self.tickers) = (from, to, note, dates, currency, converted, tickers)
        (self.line, self.growth, self.annual, self.drop, self.today, self.resets, self.cost) = (line, growth, annual, drop, today, resets, cost)
    }
}

public struct MixReply: Decodable, Sendable {
    public let id: Int
    public let trouble: String?
    public let untested: [String]?
    public let mix: Mixed?
}

// MARK: The sliders

/// `total` steps shared by what each already has, or evenly when none has any. Whole steps, the largest remainders getting the spare ones.
private func shared(_ total: Int, by had: [Int]) -> [Int] {
    let had = had.allSatisfy { $0 == 0 } ? had.map { _ in 1 } : had, all = had.reduce(0, +)
    var out = had.map { total * $0 / all }
    let order = had.indices.sorted { (total * had[$0] % all, $1) > (total * had[$1] % all, $0) }
    for i in order.prefix(total - out.reduce(0, +)) { out[i] += 1 }
    return out
}

/// The weights to start from, in steps of 5: two are 50 each, three are 35, 35 and 30.
public func equally(_ count: Int) -> [Int] { shared(20, by: Array(repeating: 1, count: count)).map { $0 * 5 } }

/// The weights after one slider moves. The others share what's left in proportion to what they had, so they always add to 100.
public func sharing(_ weights: [Int], moving i: Int, to value: Int) -> [Int] {
    guard weights.indices.contains(i), weights.count > 1 else { return weights }
    let to = (min(100, max(0, value)) + 2) / 5
    var others = weights
    others.remove(at: i)
    var out = shared(20 - to, by: others.map { $0 / 5 })
    out.insert(to, at: i)
    return out.map { $0 * 5 }
}

/// How each set of tickers was last split, so taking one out and putting it back doesn't lose it.
public struct Splits: Sendable {
    private var kept: [Set<String>: (shares: [String: Int], mix: Watchlist.Mix)] = [:]
    private var last: Watchlist.Mix?
    public init() {}

    public mutating func keep(_ mix: Watchlist.Mix, for tickers: [String]) {
        guard mix.weights.count == tickers.count else { return }
        last = mix
        kept[Set(tickers)] = (Dictionary(zip(tickers, mix.weights), uniquingKeysWith: { a, _ in a }), mix)
    }

    /// The split these had, whatever order they're in now.
    public func of(_ tickers: [String]) -> Watchlist.Mix? {
        kept[Set(tickers)].map { was in Watchlist.Mix(weights: tickers.map { was.shares[$0] ?? 0 }, strategy: was.mix.strategy, reset: was.mix.reset) }
    }

    /// An equal split, with the strategy and the reset last chosen.
    public func fresh(_ count: Int) -> Watchlist.Mix { Watchlist.Mix(weights: equally(count), strategy: last?.strategy ?? "hold", reset: last?.reset ?? true) }
}

// MARK: In words

/// 0.6 becomes "60%".
public func weight(_ share: Double) -> String { "\(Int((share * 100).rounded()))%" }

extension Mixed {
    /// Growth and the worst drop, as they're headed. Under a year there's no yearly figure.
    public var figures: [(String, String)] {
        [annual.map { ("Growth a year", percent($0)) } ?? ("Growth, under a year", percent(growth)), ("Worst drop", percent(drop))]
    }

    /// Read aloud when the answer comes. The other sliders moved too, so it starts with all of them.
    public func spoken(_ weights: [Int]) -> String {
        let list = { (shares: [String]) in zip(tickers, shares).map { "\($0.ticker) \($1)" }.joined(separator: ", ") }
        return "With \(list(weights.map { "\($0)%" })): \(annual.map { "\(percent($0)) a year" } ?? "\(percent(growth)) growth"), worst drop \(percent(drop)). \(drifted) \(list(today.map(weight)))."
    }

    /// Heads the weights on the last day, which nobody chose.
    public var drifted: String { "By \(day(to)) your split had drifted to" }

    /// How often a chosen strategy's timing stood out from luck.
    public var luck: String? {
        let known = (stood ?? []).compactMap(\.self)
        return known.isEmpty ? nil : "Its timing clearly beat random timing on \(known.count { $0 }) of these \(known.count), over all their tested years."
    }

    /// Behind the "?".
    public func help(reset: Bool) -> [String] {
        let paid = cost > 0 && cost < 0.0001 ? "under 0.01%" : (cost * 100).formatted(.number.precision(.fractionLength(2)).locale(Locale(identifier: "en_US"))) + "%"
        let january = !reset ? "Left alone: after the start the parts are never touched, so a winner takes up more and more of the mix."
            : resets == 0 ? "No January reset has come up in these days, so nothing has been paid for one."
            : "On the first day of each year when each has a price, every part goes back to its slider, by selling some of what grew and buying what lagged. Each amount moved pays that ticker's usual trading cost: \(resets) reset\(resets == 1 ? "" : "s") took \(paid) of the money in all."
        return [
            converted ? "Everything is worked out in \(currency), from each day's opening prices and closing exchange rates." : "Each ticker is in its own currency, which is the same for all of them.",
            "Money a strategy keeps in cash stays in the ticker's own currency and earns nothing.",
            "Buying at the start costs next to nothing here.",
            january,
            "Tax isn't counted, nor is changing money.",
            "While the mix is open, the chart's lines are counted as the mix is: over its days, at each day's open. The chart without the mix uses closing prices, so the two can differ by several points.",
            "Past results, not advice.",
        ]
    }
}
