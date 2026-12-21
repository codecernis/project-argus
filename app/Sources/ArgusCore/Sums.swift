import Foundation

public struct Sums: Equatable, Sendable {
    public var risk = 0.0, money = 0.0, annual = 0.0, drop = 0.0, invested = 0.0
    public var trades = 0
    public init(risk: Double = 0, money: Double = 0, annual: Double = 0, drop: Double = 0, invested: Double = 0, trades: Int = 0) {
        (self.risk, self.money, self.annual, self.drop, self.invested, self.trades) = (risk, money, annual, drop, invested, trades)
    }
}

/// The same sums as the engine, over any stretch from day `a` to day `t`.
public func sums(_ balance: [Double], held: [Double]?, from a: Int, to t: Int, days: Int) -> Sums {
    guard t > a + 1, t < balance.count else { return Sums(invested: held.map { $0.indices.contains(a) ? $0[a] : 0 } ?? 1) }
    var total = 0.0, squares = 0.0, peak = balance[a], drop = 0.0, share = 0.0, trades = 0
    for i in (a + 1)...t {
        let r = balance[i] / balance[i - 1] - 1
        total += r
        squares += r * r
        peak = max(peak, balance[i])
        drop = min(drop, balance[i] / peak - 1)
        if let held {
            share += held[i - 1]
            if abs(held[i - 1] - (i == a + 1 ? 0 : held[i - 2])) > 1e-9 { trades += 1 }
        }
    }
    let n = Double(t - a), mean = total / n
    let spread = (max(0, squares - n * mean * mean) / (n - 1)).squareRoot()
    let grown = balance[t] / balance[a]
    return Sums(
        risk: spread > 1e-12 ? mean / spread * Double(days).squareRoot() : 0, money: grown - 1,
        annual: pow(grown, Double(days) / n) - 1, drop: drop, invested: held == nil ? 1 : share / n, trades: held == nil ? 1 : trades)
}

public enum Rank: String, CaseIterable, Sendable {
    case risk = "Return for risk", money = "Money made", drop = "Worst drop"
    public func value(_ s: Sums) -> Double {
        switch self { case .risk: s.risk; case .money: s.money; case .drop: s.drop }
    }
    public func text(_ s: Sums) -> String { self == .risk ? String(format: "%.2f", s.risk) : percent(value(s)) }
}

public enum Span: String, CaseIterable, Sendable {
    case all = "All dates", ten = "Last 10 years", five = "Last 5 years", one = "Last year"
    public func start(last: Int, days: Int) -> Int {
        switch self {
        case .all: 0
        case .ten: max(0, last - 10 * days)
        case .five: max(0, last - 5 * days)
        case .one: max(0, last - days)
        }
    }
}

/// How far a balance is below its last high, each day from `a`.
public func drops(_ balance: [Double], from a: Int) -> [Double] {
    var peak = 0.0
    return balance[a...].map { peak = max(peak, $0); return $0 / peak - 1 }
}

public func growth(_ balance: [Double], from a: Int) -> [Double] { balance[a...].map { 10_000 * $0 / balance[a] } }

public struct Mood: Equatable, Sendable {
    public let name: String, gap: Double, quarters: Int
}

/// Average difference from holding, per quarter, in rising, falling and flat markets.
public func moods(_ balance: [Double], hold: [Double], from a: Int, to t: Int, days: Int) -> [Mood] {
    let quarter = days / 4
    var gaps = [0.0, 0, 0], count = [0, 0, 0], i = a
    while i + quarter <= t {
        let market = hold[i + quarter] / hold[i] - 1
        let kind = market > 0.05 ? 0 : market < -0.05 ? 1 : 2
        gaps[kind] += balance[i + quarter] / balance[i] - 1 - market
        count[kind] += 1
        i += quarter
    }
    let names = ["Rising markets (up over 5%)", "Falling markets (down over 5%)", "Flat markets"]
    return (0..<3).map { Mood(name: names[$0], gap: count[$0] == 0 ? 0 : gaps[$0] / Double(count[$0]), quarters: count[$0]) }
}

public func percent(_ v: Double) -> String {
    let p = (v * 100).rounded()
    return (p > 0 ? "+" : "") + Int(p).formatted(.number.locale(Locale(identifier: "en_US"))) + "%"
}

public func dollars(_ v: Double) -> String {
    v >= 1e6 ? String(format: "$%.1fM", v / 1e6) : v >= 1e4 ? "$\(Int((v / 1e3).rounded()))k" : v >= 1e3 ? String(format: "$%.1fk", v / 1e3) : "$\(Int(v.rounded()))"
}

private let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
public func month(_ iso: String) -> String { months[Int(iso.split(separator: "-")[1])! - 1] }
/// 2026-12-18 becomes 18 Dec 2026.
public func day(_ iso: String) -> String {
    let p = iso.split(separator: "-")
    return "\(Int(p[2])!) \(month(iso)) \(p[0])"
}
