import Foundation

/// What something made since the last close of the year before, and its worst drop on the way.
public struct Year: Sendable, Equatable {
    public let gain, drop: Double
    public init(gain: Double, drop: Double) { (self.gain, self.drop) = (gain, drop) }

    /// The last `days` changes of a balance.
    init(_ balance: [Double], days: Int) {
        let part = balance.suffix(max(1, min(days + 1, balance.count)))
        var top = part.first ?? 1, worst = 0.0
        for v in part { top = max(top, v); if top > 0 { worst = min(worst, v / top - 1) } }
        self.init(gain: (part.first ?? 0) > 0 ? part.last! / part.first! - 1 : 0, drop: worst)
    }
}

/// A strategy with its year.
public struct Placed: Sendable, Identifiable {
    public let strategy: Strategy, year: Year
    public var id: String { strategy.id }
}

extension TickerResult {
    /// The year the prices end in.
    public var year: String { String(through.prefix(4)) }
    private var yearDays: Int { price.close.count - 1 - ranges[0].from }
    public var heldYear: Year { Year(hold.balance, days: yearDays) }
    /// Every strategy, the most profit this year first.
    public var thisYear: [Placed] {
        strategies.map { Placed(strategy: $0, year: Year($0.balance, days: yearDays)) }
            .sorted { $0.year.gain == $1.year.gain ? $0.strategy.name < $1.strategy.name : $0.year.gain > $1.year.gain }
    }
}

/// The best two and the worst two, the best first. None with fewer than four, or one would be both.
public func bestAndWorst(_ all: [Placed]) -> [(title: String, good: Bool, placed: Placed)] {
    let n = all.count
    return n < 4 ? [] : [("Best", true, all[0]), ("2nd best", true, all[1]), ("2nd worst", false, all[n - 2]), ("Worst", false, all[n - 1])]
}

/// Which strategies are drawn in colour: the chosen one, all of a few, or the best two and worst two of many. The rest are grey.
public func coloured(_ found: [Placed], of all: [Placed], chosen: String?) -> Set<String> {
    if let chosen { return [chosen] }
    if found.count <= 4 { return Set(found.map(\.id)) }
    return Set(bestAndWorst(all).map(\.placed.id)).intersection(found.map(\.id))
}

/// "Just holding made +5% so far in 2026. 2 of 5 made more.", in the numbers as they're shown.
public func yearTruth(_ all: [Placed], held: Year, year: String) -> String {
    guard !all.isEmpty else { return "No strategy could be tested here." }
    let shown = { (v: Double) in (v * 100).rounded() }, more = all.count { shown($0.year.gain) > shown(held.gain) }
    let did = shown(held.gain) == 0 ? "is level" : shown(held.gain) < 0 ? "lost \(percent(-held.gain).dropFirst())" : "made \(percent(held.gain))"
    return "Just holding \(did) so far in \(year). \(count(more, of: all.count)) did better."
}
