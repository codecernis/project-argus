import Foundation

public let offline = "couldn't download anything from Yahoo; is the network on?"

/// Up to four strategies, in the order they were ticked.
public struct Picks: Equatable, Sendable {
    public static let most = 4
    public private(set) var ids: [String]
    public init(_ ids: [String] = []) { self.ids = Array(ids.prefix(Self.most)) }
    public var full: Bool { ids.count >= Self.most }
    public mutating func toggle(_ id: String) {
        if let i = ids.firstIndex(of: id) { ids.remove(at: i) } else if !full { ids.append(id) }
    }
    /// Makes sure it's in, giving up the last one if there's no room.
    public mutating func include(_ id: String) {
        guard !ids.contains(id) else { return }
        if full { ids.removeLast() }
        ids.append(id)
    }
    public mutating func keep(only known: [String]) { ids.removeAll { !known.contains($0) } }
}

/// Once a day, unless the last try reached nothing. The day turns at midnight UTC, 8am in Kuala Lumpur:
/// by then both New York and Bitcoin have closed. At local midnight New York would still be trading.
public func needsRefresh(_ status: Status?, assets: Int, now: Date) -> Bool {
    guard let status, let checked = ISO8601DateFormatter().date(from: status.checked) else { return true }
    var utc = Calendar(identifier: .gregorian)
    utc.timeZone = .gmt
    return !utc.isDate(checked, inSameDayAs: now) || status.problems.count >= max(1, assets)
}

/// True when the tests haven't been run on the saved prices, say because Argus was closed halfway.
public func needsRun(_ status: Status?, _ index: Index?) -> Bool {
    guard let index else { return true }
    guard let saved = status?.fingerprint else { return false }
    return index.fingerprint != saved
}

/// What the reader needs to be told, worst first.
public func notices(_ status: Status?, _ index: Index?, failed: [String: String] = [:]) -> [String] {
    var out: [String] = []
    if let problems = status?.problems, !problems.isEmpty {
        if Set(problems.values) == [offline] {
            out.append("Couldn't reach Yahoo, \(index == nil ? "and there are no saved prices yet" : "so these are the last good prices"). Is the network on?")
        } else {
            for (ticker, why) in problems.sorted(by: { $0.key < $1.key }) {
                let stuck = index?.assets.first { $0.ticker == ticker }.map { "still at \(day($0.through))" } ?? "missing"
                out.append("\(ticker) is \(stuck): \(why)")
            }
        }
    }
    for (file, why) in (index?.broken ?? [:]).sorted(by: { $0.key < $1.key }) { out.append("\(file) was skipped: \(why)") }
    for (id, why) in failed.sorted(by: { $0.key < $1.key }) {
        out.append("\(index?.strategies.first { $0.id == id }?.name ?? id) failed on this asset: \(why)")
    }
    return out
}

/// "SPY done (3 of 11)" is 3/11.
public func progress(_ line: String) -> Double? {
    guard let m = line.firstMatch(of: /done \((\d+) of (\d+)\)/), let a = Double(m.1), let b = Double(m.2), b > 0 else { return nil }
    return a / b
}

/// The reason, plus how much is held when it's only partly in.
public func explain(_ reason: String, held: Double) -> String {
    held > 0 && held < 0.995 ? "\(reason) That's \(Int((held * 100).rounded()))% invested." : reason
}

public func luckText(_ luck: Double?, tried: Int, assets: Int) -> String {
    guard let luck else { return "It never changes its mind, so there's no timing to test." }
    return "Over all dates, it beat \(Int((luck * 100).rounded()))% of random timings of the same trades. With \(tried) strategies tried on \(assets) assets, a few will look good by luck."
}

/// Dollar lines for a chart, each the same percentage apart.
public func dollarTicks(_ low: Double, _ high: Double) -> [Double] {
    var out: [Double] = []
    for step in [2.0, 1.25, 1.05] {
        out = []
        var v = 10_000.0
        while v / step >= low { v /= step }
        while v < low { v *= step }
        while v <= high { out.append(v); v *= step }
        if out.count >= 3 { break }
    }
    while out.count > 6 { out = out.enumerated().filter { $0.offset % 2 == 0 }.map(\.element) }
    return out
}
