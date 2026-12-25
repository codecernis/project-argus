import Foundation

private let english = Locale(identifier: "en_US")

public func percent(_ v: Double) -> String {
    let p = min(max((v * 100).rounded(), -1e15), 1e15)
    return (p > 0 ? "+" : p < 0 ? "−" : "") + Int(abs(p)).formatted(.number.locale(english)) + "%"
}

public func score(_ v: Double) -> String { String(format: "%.2f", v) }

/// Rounded down, and never "100%".
public func luckText(_ luck: Double?) -> String {
    guard let luck else { return "It traded too little to tell skill from luck." }
    let beat = min(99, Int(luck * 100 + 1e-9))
    return "Its timing beat \(beat)% of random tries. That isn't a \(beat)% chance it works."
}

/// "+96% over the last 5 years, dividends included", if it's a kind that can pay any. Over the whole history it's how many times over.
public func changeText(_ s: Stretch, since: String, kind: String) -> String {
    let year = since.prefix(4), times = s.change + 1
    let words = switch s.id {
    case "YTD": "\(percent(s.change)) so far in \((Int(year) ?? 0) + 1)"
    case "1Y": "\(percent(s.change)) over the last year"
    case "5Y": "\(percent(s.change)) over the last 5 years"
    default: "\(times.formatted(.number.precision(.fractionLength(times < 9.95 ? 1 : 0)).locale(english))) times its price in \(year)"
    }
    return words + (["EQUITY", "ETF", "MUTUALFUND"].contains(kind) ? ", dividends included" : kind == "INDEX" ? ", without dividends" : "")
}

/// One strategy against just holding: the ride, then the money, so a smoother one that made less can't pass for a win.
public func against(_ s: Strategy, _ hold: Hold) -> String {
    let mine = percent(s.measures.annual), theirs = percent(hold.measures.annual)
    let money = mine == theirs ? "It made about the same: \(mine) a year." : "It made \(s.measures.annual > hold.measures.annual ? "more" : "less"): \(mine) a year against \(theirs)."
    return "\(s.verdict.word). \(money)"
}

private func count(_ n: Int, of all: Int) -> String { n == 0 ? "None" : n == all && all > 1 ? "All \(all)" : "\(n) of \(all)" }

/// What the strategies came to, in returns as they're shown.
public func truth(_ r: TickerResult) -> String {
    let all = r.strategies.count
    guard all > 0 else { return "No strategy could be tested here." }
    let shown = { (m: Measures) in (m.annual * 100).rounded() }
    let more = r.strategies.count { shown($0.measures) > shown(r.hold.measures) }, smoother = r.strategies.count { $0.verdict != .no }
    return "\(count(more, of: all)) made more than just holding. \(count(smoother, of: all)) gave a smoother ride for the return."
}

/// 2026-12-02 becomes 2 Dec 2026.
public func day(_ iso: String) -> String {
    let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    let p = iso.split(separator: "-").compactMap { Int($0) }
    guard p.count == 3, (1...12).contains(p[1]) else { return iso }
    return "\(p[2]) \(months[p[1] - 1]) \(p[0])"
}

/// "my_idea" has no name in the file, so its id is made readable.
public func failedLine(_ id: String, _ why: String) -> String {
    let name = id.replacingOccurrences(of: "_", with: " ")
    return "\(name.prefix(1).uppercased())\(name.dropFirst()): \(why)"
}

public func promisedText(_ promised: Double, _ got: Double) -> String {
    "While learning it scored \(score(promised)). When tested it scored \(score(got))."
}

public func tallyText(_ t: Tally) -> String? {
    guard t.tested > 0 else { return nil }
    let expected = t.expected < 0.5 ? "less than 1" : "about \(Int(t.expected.rounded()))"
    return "You've tested \(t.tested) combination\(t.tested == 1 ? "" : "s"). \(t.lucky) beat 95% of random timings. Luck alone would give \(expected)."
}

public func ranked(_ all: [Strategy]) -> [Strategy] {
    all.sorted { $0.measures.risk == $1.measures.risk ? $0.name < $1.name : $0.measures.risk > $1.measures.risk }
}

/// Which of `count` points to draw: about `most` of them, always with the first and last.
public func thinned(_ count: Int, to most: Int) -> [Int] {
    guard count > 1 else { return Array(0..<max(0, count)) }
    let step = max(1, (count - 1 + most - 2) / max(1, most - 1))
    return Array(stride(from: 0, to: count - 1, by: step)) + [count - 1]
}

/// Round numbers for a log scale, between 2 and 7 of them.
public func ticks(_ low: Double, _ high: Double) -> [Double] {
    guard low > 0, high > low else { return [] }
    let decades = Int(floor(log10(low)))...Int(ceil(log10(high)))
    for set in [[1, 2, 5], [1, 1.5, 2, 3, 5, 7], [1, 3], [1]] as [[Double]] {
        let found = decades.flatMap { d in set.map { $0 * pow(10, Double(d)) } }.filter { $0 >= low && $0 <= high }
        if (3...7).contains(found.count) { return found }
        if set == [1], found.count > 7 { return found.enumerated().filter { $0.offset % (found.count / 6 + 1) == 0 }.map(\.element) }
    }
    // A narrow range: even steps.
    let rough = (high - low) / 4, unit = pow(10, floor(log10(rough)))
    let step = unit * ([1.0, 2, 2.5, 5, 10].first { $0 * unit >= rough } ?? 10)
    return Array(stride(from: ceil(low / step) * step, through: high, by: step))
}

/// 2_500_000 becomes 2.5M.
public func short(_ v: Double) -> String {
    if v < 1 { return v.formatted(.number.precision(.significantDigits(1...2)).locale(english)) }
    let (size, letter) = v >= 1e9 ? (1e9, "B") : v >= 1e6 ? (1e6, "M") : v >= 1e3 ? (1e3, "k") : (1, "")
    return (v / size).formatted(.number.precision(.fractionLength(0...2)).locale(english)) + letter
}

/// Whether the engine's time stamp is from before today, here.
public func earlierDay(_ ran: String, now: Date) -> Bool {
    let plain = ran.replacing(/\.\d+/, with: "")
    guard let then = ISO8601DateFormatter().date(from: plain) else { return true }
    return then < Calendar.current.startOfDay(for: now)
}

public func beatsText(_ beats: Int) -> String { beats == 0 ? "None clearly better" : "\(beats) clearly better" }

public func clean(_ ticker: String) -> String { ticker.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() }
