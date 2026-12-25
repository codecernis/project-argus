import Foundation

/// A small picture of a figure. Sizes run from 0 to 1, or down to -1 for losses, and every mark carries its own words, so nothing needs a key.
public enum Figure: Sendable, Equatable {
    public struct Mark: Sendable, Equatable {
        public let label, text: String
        /// Nil when it isn't known, which is drawn as a gap and never as zero.
        public let size: Double?
        /// The one the figure is about. The others are there to compare it with.
        public var main = true
        /// Set a little apart from the ones before it.
        public var apart = false
    }
    /// Where something sits between a lowest and a highest.
    case place(at: Double, low: String, high: String)
    /// Several places on one scale.
    case dots([Mark])
    /// Bars side by side on one scale from zero.
    case bars([Mark])
    /// The same over time, oldest first. Losses hang below the line.
    case columns([Mark])
    /// Slices of a whole, and what's left of it.
    case parts([Double])
    /// The price itself, from a high to its lowest point and back, or to the last day if it isn't back.
    case dip([Double], low: Int, back: Bool, high: String, bottom: String)
    /// Days from today, on a line six months long.
    case ahead(days: Int, estimate: Bool)

    /// What a row of years says that its sentence doesn't, for reading aloud.
    public var spoken: String {
        guard case .columns(let all) = self else { return "" }
        return all.map { "\($0.label): \($0.text)" }.joined(separator: ", ") + "."
    }
}

/// How high each value sits in a tile, from 0 to 1. The scale is never narrower than two fifths of the highest, so a quiet year looks quiet.
public func heights(_ values: [Double]) -> [Double] {
    guard let low = values.min(), let high = values.max(), low.isFinite, high.isFinite else { return [] }
    let width = max(high - low, abs(high) * 0.4), start = (low + high - width) / 2
    return values.map { width > 0 ? ($0 - start) / width : 0.5 }
}

private func finite(_ v: Double?) -> Double? { v.flatMap { $0.isFinite ? $0 : nil } }

/// Marks sized against the largest of them, or against `least` if they're all smaller. `apart` sets the last one away from the rest.
public func marks(_ all: [(label: String, value: Double?, text: String)], least: Double = 0, main: Int? = nil, apart: Bool = false) -> [Figure.Mark] {
    let most = max(least, all.compactMap { finite($0.value).map(abs) }.max() ?? 0)
    return all.enumerated().map { i, x in .init(label: x.label, text: x.text, size: finite(x.value).map { most > 0 ? $0 / most : 0 }, main: main.map { $0 == i } ?? true, apart: apart && i == all.count - 1) }
}

/// Places on one scale, which is never so narrow that a small gap looks like a large one.
func places(_ all: [(label: String, value: Double, text: String)], narrowest: Double) -> [Figure.Mark] {
    let values = all.map(\.value)
    guard let low = values.min(), let high = values.max(), high.isFinite, low.isFinite else { return [] }
    let width = max(high - low, narrowest), start = (low + high - width) / 2
    return all.enumerated().map { .init(label: $1.label, text: $1.text, size: width > 0 ? ($1.value - start) / width : 0.5, main: $0 == 0) }
}

/// The first day on or after a date. The dates are in order.
func index(of date: String, in dates: [String]) -> Int {
    var low = 0, high = dates.count
    while low < high { let middle = (low + high) / 2; if dates[middle] < date { low = middle + 1 } else { high = middle } }
    return low
}

/// A fall and the way back, as shares of where it started.
func dip(_ x: Ride, _ price: Price, high: String, bottom: String) -> Figure? {
    guard let top = x.top, let low = x.bottom else { return nil }
    let dates = price.dates, from = index(of: top, in: dates), at = index(of: low, in: dates), end = x.back.map { index(of: $0, in: dates) } ?? dates.count - 1
    guard from < at, at <= end, end < dates.count, price.close[from] > 0 else { return nil }
    let part = Array(price.close[from...end]), kept = thinned(part, to: 240)
    let lowest = kept.min { abs($0 - (at - from)) < abs($1 - (at - from)) } ?? 0
    return .dip(kept.map { part[$0] / part[0] }, low: kept.firstIndex(of: lowest) ?? 0, back: x.back != nil, high: high, bottom: bottom)
}

/// Just enough of a saved result to draw its tile. Older formats will do.
public struct Glance: Decodable, Sendable, Equatable {
    public let kind, currency: String
    /// The last day it has.
    public let through: String
    public let close: [Double]
    /// Over the last year, or as long as there is.
    public let change: Double
    private enum Keys: String, CodingKey { case kind, currency, price }
    private struct Closes: Decodable { let dates: [String]; let close: [Double] }

    public init(from decoder: any Decoder) throws {
        let all = try decoder.container(keyedBy: Keys.self), price = try all.decode(Closes.self, forKey: .price)
        kind = try all.decode(String.self, forKey: .kind)
        currency = try all.decode(String.self, forKey: .currency)
        guard price.dates.count == price.close.count, price.close.count > 1, let last = price.dates.last, let year = Int(last.prefix(4)) else {
            throw DecodingError.dataCorruptedError(forKey: .price, in: all, debugDescription: "No prices")
        }
        through = last
        let part = Array(price.close[min(index(of: "\(year - 1)\(last.dropFirst(4))", in: price.dates), price.close.count - 2)...])
        close = thinned(part, to: 160).map { part[$0] }
        change = part[0] > 0 ? part.last! / part[0] - 1 : 0
    }
}

extension Home {
    public func glance(_ ticker: String) -> Glance? {
        guard !ticker.contains("/"), !ticker.hasPrefix("."), let data = try? Data(contentsOf: url.appendingPathComponent("tickers/\(ticker)/result.json")) else { return nil }
        return try? JSONDecoder().decode(Glance.self, from: data)
    }
}
