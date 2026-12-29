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

/// How far apart things stand. Each is wider than the next, so what belongs together looks it.
public enum Space {
    /// The window's edge, between cards, a card's own edge, and between the figures in it.
    public static let edge = 32.0, cards = 24.0, inside = 20.0, figures = 16.0
    /// A page grows no wider than this, or its lines get too long to read.
    public static let widest = 1240.0
}

/// The chart's panel, a third of the window at most.
public func chartHeight(window: Double) -> Double { min(360, (window * 0.33).rounded(.down)) }

/// The strategies' panel, given what's inside the window's edges.
public func panelWidth(_ inside: Double) -> Double { min(inside, max(340, min(380, inside * 0.32))) }
/// Whether the page can move over for it. If not, it goes over the page.
public func panelBeside(_ inside: Double) -> Bool { inside - panelWidth(inside) - Space.cards >= 380 }
/// How wide the page is.
public func pageWidth(_ inside: Double, panel: Bool) -> Double { min(Space.widest, panel && panelBeside(inside) ? inside - panelWidth(inside) - Space.cards : inside) }

/// The comparison table: how wide its row names and each ticker's column are, in a card this wide. The names give way first. Under 88 points a column can't hold a price, so each row becomes a block.
public func compareColumns(_ width: Double, _ count: Int) -> (label: Double, column: Double, blocks: Bool) {
    let column = { (label: Double) in ((width - label) / Double(max(1, count)) - 12).rounded(.down) }
    let label = width >= 700 && column(180) >= 98 ? 180.0 : 130
    return (label, column(label), column(label) < 88)
}
/// Whether the strategies fit beside a comparison without taking its table's columns away.
public func compareBeside(_ inside: Double, _ count: Int) -> Bool {
    let blocks = { (panel: Bool) in compareColumns(pageWidth(inside, panel: panel) - Space.inside * 2, count).blocks }
    return panelBeside(inside) && (!blocks(true) || blocks(false))
}

/// What Escape can close, the latest first.
public enum Layer: Sendable { case strategy, panel, chart, page }
public func closes(chosen: Bool, panel: Bool, full: Bool) -> Layer { chosen ? .strategy : panel ? .panel : full ? .chart : .page }

/// Whether there's room for two columns. A strategy's name and its two bars need about 360 points.
public func twoColumns(_ content: Double) -> Bool { content >= 760 }
/// One of two columns, or the whole width where there's room for only one.
public func columnWidth(_ content: Double) -> Double { twoColumns(content) ? ((content - Space.cards) / 2).rounded(.down) : content }

/// How wide the label by the pointer is, for its longest name and the characters in its longest figure. Room for a date at least, and for a strategy's name at most.
public func labelWidth(names: [String], longest: Int) -> Double { min(252, max(110, 54 + 9 * Double(names.map(\.count).max() ?? 0) + 7.5 * Double(longest))) }

/// Where the label by the pointer goes: the corner beside it that hides least of the lines. Top right if they tie, then below, then the left.
public func labelSpot(at x: Double, label: CGSize, in size: CGSize, over points: [CGPoint]) -> CGPoint {
    // Too big to stand beside the pointer everywhere: under the chart and its dates instead.
    if label.height > size.height / 2 || size.width < 2 * (label.width + 12) { return CGPoint(x: max(0, min(x - label.width / 2, size.width - label.width)), y: size.height + 26) }
    let right = x + 12, left = x - 12 - label.width, top = 6.0, bottom = max(top, size.height - 6 - label.height)
    let sides = [right, left].filter { $0 >= 0 && $0 + label.width <= size.width }
    let spots = sides.flatMap { [CGPoint(x: $0, y: top), CGPoint(x: $0, y: bottom)] }
    func hidden(_ spot: CGPoint) -> Int {
        let across = (spot.x - 4)...(spot.x + label.width + 4), down = (spot.y - 4)...(spot.y + label.height + 4)
        return points.filter { across.contains($0.x) && down.contains($0.y) }.count
    }
    return spots.min { hidden($0) < hidden($1) } ?? CGPoint(x: 0, y: top)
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

/// How far a test has got, from the engine's "Testing Breakout (1 of 5)": what's finished, and how many there are.
public func progress(_ line: String) -> (done: Int, all: Int)? {
    guard let found = line.firstMatch(of: /\((\d+) of (\d+)\)$/), let now = Int(found.1), let all = Int(found.2), all > 0, (1...all).contains(now) else { return nil }
    return (now - 1, all)
}

/// A symbol for a kind of ticker, from Yahoo's name for it or the menu's.
public func symbol(kind: String) -> String {
    switch kind {
    case "ETF", "MUTUALFUND", "Funds": "square.stack.3d.up"
    case "CRYPTOCURRENCY", "Crypto": "circle.hexagongrid"
    case "CURRENCY", "Currencies": "arrow.left.arrow.right.circle"
    case "FUTURE", "Commodities": "shippingbox"
    case "INDEX", "Indexes": "square.grid.3x3"
    default: "building.2"
    }
}

/// A strategy's symbol. One you wrote yourself gets a plain one.
public func symbol(strategy id: String) -> String {
    ["breakout": "arrow.up.and.line.horizontal.and.arrow.down", "buy_the_dip": "hourglass", "momentum": "forward", "moving_average_cross": "alternatingcurrent", "steady_risk": "dial.medium",
     "monthly_trend": "calendar", "average_of_five": "person.2", "winter_only": "snowflake", "turn_of_month": "moonphase.waxing.crescent"][id] ?? "function"
}

extension Topic {
    public var symbol: String {
        switch self {
        case .lately: "clock"
        case .what: "doc.text.magnifyingglass"
        case .healthy: "stethoscope"
        case .expensive: "tag"
        case .ride: "water.waves"
        case .pay: "banknote"
        case .coming: "calendar"
        }
    }
}

/// Where tags of a height go down the side, as near as they can to where they'd like, without touching. In the order they were given.
public func tagSpots(_ wanted: [Double], height: Double, in room: ClosedRange<Double>) -> [Double] {
    let order = wanted.indices.sorted { wanted[$0] == wanted[$1] ? $0 < $1 : wanted[$0] < wanted[$1] }
    var spots = wanted, next = room.lowerBound
    for i in order { spots[i] = max(next, wanted[i]); next = spots[i] + height }
    // Whatever ran off the bottom pushes the ones above it back up.
    var last = room.upperBound - height
    for i in order.reversed() { spots[i] = min(spots[i], last); last = spots[i] - height }
    return spots
}
