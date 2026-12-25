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
    // Said aloud: an eight, an eleven, an eighteen, an eighty-one.
    let a = beat == 8 || beat == 11 || beat == 18 || (80...89).contains(beat) ? "an" : "a"
    return "For the bumps taken, it did better than \(beat)% of random buy and sell dates. That isn't \(a) \(beat)% chance it works."
}

/// The setting of the last three months, given each one's in order. The result beside it came from all of them.
public func settingText(_ id: String, _ all: [String]) -> String? {
    guard let last = all.last, !last.isEmpty else { return nil }
    let plain = switch id {
    case "buy_the_dip": "buys below \(last)"
    case "steady_risk": "yearly swings near \(last.replacing(" swings", with: ""))"
    default: last
    }
    return Set(all).count > 1 ? "Setting now: \(plain). Re-chosen each quarter." : "Setting in use: \(plain)."
}

/// "+96% over the last 5 years, dividends included", if it's a kind that can pay any. Over the whole history it's how many times over.
public func changeText(_ s: Stretch, since: String, kind: String) -> String {
    let year = since.prefix(4), times = s.change + 1
    let words = switch s.id {
    case "YTD": "\(percent(s.change)) so far in \((Int(year) ?? 0) + 1)"
    case "1Y": "\(percent(s.change)) over the last year"
    case "5Y": "\(percent(s.change)) over the last 5 years"
    default: times < 1 ? "\(percent(s.change)) since \(year)" : "\(times.formatted(.number.precision(.fractionLength(times < 9.95 ? 1 : 0)).locale(english))) times its price in \(year)"
    }
    return words + (["EQUITY", "ETF", "MUTUALFUND"].contains(kind) ? ", dividends included" : kind == "INDEX" ? ", without dividends" : "")
}

/// One strategy against just holding: the money, then the ride, so a smoother one that made less can't pass for a win.
public func against(_ s: Strategy, _ hold: Hold) -> String {
    let mine = percent(s.measures.annual), theirs = percent(hold.measures.annual)
    let up = s.measures.annual > hold.measures.annual, lost = max(s.measures.annual, hold.measures.annual) < 0
    let money = mine == theirs ? "It made about the same: \(mine) a year." : "It \(lost ? "lost" : "made") \(up != lost ? "more" : "less"): \(mine) a year against \(theirs)."
    // Return for the bumps means little when there was no return.
    return "\(money) " + (lost ? "When both lose, being less bumpy says little." : "\(s.verdict.word).")
}

private func count(_ n: Int, of all: Int) -> String { n == 0 ? "None" : n == all && all > 1 ? "All \(all)" : "\(n) of \(all)" }

/// What the strategies came to, in returns as they're shown.
public func truth(_ r: TickerResult) -> String {
    let all = r.strategies.count
    guard all > 0 else { return "No strategy could be tested here." }
    let shown = { (m: Measures) in (m.annual * 100).rounded() }
    let more = r.strategies.count { shown($0.measures) > shown(r.hold.measures) }, smoother = r.strategies.count { $0.verdict != .no }
    return "\(count(more, of: all)) made more than just holding. \(count(smoother, of: all)) \(smoother == 1 ? "was" : "were") less bumpy for what \(smoother == 1 ? "it" : "they") made."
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

public func tallyText(_ t: Tally) -> String? {
    guard t.tested > 0 else { return nil }
    let expected = t.expected < 0.5 ? "less than 1" : "about \(Int(t.expected.rounded()))"
    return "You've tested \(t.tested) combination\(t.tested == 1 ? "" : "s"). \(t.lucky) beat 95% of random timings. Luck alone would give \(expected)."
}

public func ranked(_ all: [Strategy]) -> [Strategy] {
    all.sorted { $0.measures.risk == $1.measures.risk ? $0.name < $1.name : $0.measures.risk > $1.measures.risk }
}

/// Which points to draw: about `most` of them, always with the first, the last, and each part's lowest and highest, so no peak or fall is lost.
public func thinned(_ values: [Double], to most: Int) -> [Int] {
    let n = values.count, parts = max(1, most / 2)
    guard n > most else { return Array(values.indices) }
    var out = [0]
    for part in 0..<parts {
        let here = (part * n / parts)..<((part + 1) * n / parts)
        guard let low = here.min(by: { values[$0] < values[$1] }), let high = here.max(by: { values[$0] < values[$1] }) else { continue }
        for i in [min(low, high), max(low, high)] where i > out.last! { out.append(i) }
    }
    return out.last == n - 1 ? out : out + [n - 1]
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
    let unit = pow(10, floor(log10((high - low) / 4)))
    let even = { (step: Double) in Array(stride(from: ceil(low / step) * step, through: high, by: step)) }
    return [10, 5, 2.5, 2, 1].lazy.map { even($0 * unit) }.first { $0.count >= 3 } ?? even(unit)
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

public func beatsText(_ beats: Int) -> String { beats == 0 ? "None stood out" : "\(beats) stood out" }

/// The engine's notes by where they matter: above everything, beside the strategies, or in small print.
public func placed(_ notes: [String]) -> (top: [String], strategies: [String], foot: [String]) {
    let foot = notes.filter { $0.hasPrefix("Widened") }, some = notes.filter { $0.contains("the open only repeats") }
    return (notes.filter { !foot.contains($0) && !some.contains($0) }, some, foot)
}

public func clean(_ ticker: String) -> String { ticker.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() }
