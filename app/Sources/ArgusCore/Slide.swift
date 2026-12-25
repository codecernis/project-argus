import Foundation

/// A number in a strategy's setting that can be dragged. (SwiftUI has the name Slider.)
public struct Knob: Decodable, Sendable, Equatable {
    public let name: String
    public let low, high, step: Int
    /// Where it stands for each holding time, in `Horizon`'s order.
    public let starts: [Int]
    public let unit: String

    public func start(_ h: Horizon) -> Int { zip(Horizon.allCases, starts).first { $0.0 == h }?.1 ?? low }
    /// The nearest place it can stop.
    public func snapped(_ v: Double) -> Int { min(high, max(low, low + Int(((v - Double(low)) / Double(step)).rounded()) * step)) }

    public func said(_ v: Int) -> String {
        switch unit {
        case "days": "\(v) day\(v == 1 ? "" : "s")"
        case "%": "\(v)%"
        case "month": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][min(12, max(1, v)) - 1]
        default: "\(v)"
        }
    }
}

/// The sliders after one is dragged. Where two have an order to keep, the one that's dragged pushes the other.
public func pushed(_ now: [Int], _ i: Int, to v: Double, _ all: [Knob], order: String) -> [Int] {
    guard now.count == all.count, all.indices.contains(i) else { return now }
    var out = now
    out[i] = all[i].snapped(v)
    guard all.count == 2, !order.isEmpty else { return out }
    let fits = { (first: Int, second: Int) in order == "rising" ? first < second : first >= second }
    if fits(out[0], out[1]) { return out }
    let other = 1 - i, places = Array(stride(from: all[other].low, through: all[other].high, by: all[other].step))
    let ok = places.filter { i == 0 ? fits(out[0], $0) : fits($0, out[1]) }
    guard let near = ok.min(by: { abs($0 - out[other]) < abs($1 - out[other]) }) else { return now }
    out[other] = near
    return out
}

/// What the app asks `argus try`: a strategy with values, or a number of years of buying monthly.
public struct Ask: Encodable, Sendable {
    public let id: Int, ticker, through: String
    public var strategy: String?, values: [Int]?, years: Int?
    public init(id: Int, ticker: String, through: String, strategy: String? = nil, values: [Int]? = nil, years: Int? = nil) {
        (self.id, self.ticker, self.through, self.strategy, self.values, self.years) = (id, ticker, through, strategy, values, years)
    }
}

/// A strategy at settings you chose.
public struct Attempt: Decodable, Sendable {
    public let id: Int
    public let balance: [Double]
    public let annual, drop, position: Double
    public let recent: Double?
    public init(id: Int, balance: [Double], annual: Double, drop: Double, position: Double, recent: Double?) {
        (self.id, self.balance, self.annual, self.drop, self.position, self.recent) = (id, balance, annual, drop, position, recent)
    }
}

/// The same amount bought every month, for 1 a month.
public struct Plan: Decodable, Sendable {
    public let id, years, most, paid: Int
    public let worth, low: Double
    public let since: String
    /// At each purchase, and now.
    public let values: [Double]
    public init(id: Int, years: Int, most: Int, paid: Int, worth: Double, low: Double, since: String, values: [Double]) {
        (self.id, self.years, self.most, self.paid, self.worth, self.low, self.since, self.values) = (id, years, most, paid, worth, low, since, values)
    }
}

/// Something `argus try` couldn't do.
public struct Refusal: Decodable, Sendable { public let id: Int?; public let trouble: String }

/// How much it holds now.
public func inText(_ position: Double) -> String { position <= 0 ? "Out" : position >= 0.995 ? "In" : "\(Int((position * 100).rounded()))% in" }

/// What's honest to say about a setting you picked by looking.
public func attemptText(_ a: Attempt, hold: Hold, tries: Int, ticker: String) -> String {
    let shown = { (v: Double) in (v * 100).rounded() }
    let all = shown(a.annual) > shown(hold.measures.annual)
    let lately = a.recent.flatMap { mine in hold.recent.map { shown(mine) > shown($0) } }
    let first = switch (all, lately) {
    case (true, true?): "It made more than just holding, and in the last 5 years too."
    case (true, false?): "It made more than just holding, but not in the last 5 years."
    case (false, true?): "It made no more than just holding overall, but did in the last 5 years."
    case (false, false?): "It made no more than just holding, overall or in the last 5 years."
    case (true, nil): "It made more than just holding."
    case (false, nil): "It made no more than just holding."
    }
    return first + " You've tried \(tries) setting\(tries == 1 ? "" : "s") on \(ticker), knowing how things turned out. Try enough and one always looks good."
}
