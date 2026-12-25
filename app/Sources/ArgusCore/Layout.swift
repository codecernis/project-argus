import Foundation

/// A strategy's worth over the price chart from day `from`. It starts at that day's price, or where its test starts if that's later, and ends on the last day.
public func line(_ balance: [Double], over close: [Double], from: Int) -> [Double] {
    let offset = close.count - balance.count, first = max(from, offset)
    guard offset >= 0, close.indices.contains(first), balance[first - offset] > 0 else { return [] }
    let scale = close[first] / balance[first - offset]
    return balance[(first - offset)...].map { $0 * scale }
}

/// Where to name the years, or the months when there are two years or less. With over `most` years, only every 2nd, 5th, 10th and so on.
public func dateLabels(_ dates: [String], most: Int = .max) -> [(at: Int, text: String)] {
    guard let first = dates.first, let last = dates.last, let from = Int(first.prefix(4)), let to = Int(last.prefix(4)) else { return [] }
    let long = to - from > 2 || (to - from == 2 && last.dropFirst(4) > first.dropFirst(4)), part = long ? 4 : 7
    let every = [1, 2, 5, 10, 20].first { (to - from) / $0 < most } ?? 50
    return dates.indices.dropFirst().filter { dates[$0].prefix(part) != dates[$0 - 1].prefix(part) && (!long || (Int(dates[$0].prefix(4)) ?? 0) % every == 0) }.map { i in
        let year = String(dates[i].prefix(4))
        return (i, long || year != dates[i - 1].prefix(4) ? year : String(day(dates[i]).split(separator: " ")[1]))
    }
}

/// The sidebar's width. Expanded it's half, unless that leaves the chart under 480.
public func sidebarWidth(content: Double, wide: Bool) -> Double {
    let gap = 12.0
    return wide ? max(380, min((content - gap) / 2, content - gap - 480)) : 380
}

private func date(_ iso: String) -> Date? { try? Date(iso + "T00:00:00Z", strategy: .iso8601) }

/// Whole days from one date to another.
public func daysBetween(_ from: String, _ to: String) -> Int? {
    guard let a = date(from), let b = date(to) else { return nil }
    return Int((b.timeIntervalSince(a) / 86_400).rounded())
}

/// How fresh a result is. From a week old it's worth a warning.
public func age(through: String, today: String) -> (text: String, old: Bool) {
    (daysBetween(through, today) ?? 0) >= 7 ? ("These figures are from \(day(through)). Test again for newer ones.", true) : ("As of \(day(through))", false)
}

/// "5 years", "14 months" or "12 days".
public func span(_ from: String, _ to: String) -> String {
    let days = daysBetween(from, to) ?? 0
    let (n, unit) = days >= 700 ? (Int((Double(days) / 365.25).rounded()), "year") : days >= 60 ? (Int((Double(days) / 30.4).rounded()), "month") : (days, "day")
    return "\(n) \(unit)\(n == 1 ? "" : "s")"
}
