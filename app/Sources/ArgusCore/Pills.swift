import Foundation

/// A few words on a coloured shape. The words carry the meaning, and the colour only helps.
public struct Pill: Sendable, Equatable {
    /// `careful` is amber. `quiet` is grey. `lit` takes the colour of what it's about.
    public enum Tone: Sendable { case lit, careful, quiet }
    public let text: String, tone: Tone
    public init(_ text: String, _ tone: Tone = .lit) { (self.text, self.tone) = (text, tone) }
}

/// What sort of idea a strategy is. Nil for one you wrote yourself.
public enum Kind: String, Sendable, CaseIterable { case trend = "Trend", dip = "Dip", calendar = "Calendar", steady = "Steady", blend = "Blend" }
public func kind(strategy id: String) -> Kind? {
    switch id {
    case "breakout", "momentum", "moving_average_cross", "monthly_trend": .trend
    case "buy_the_dip": .dip
    case "winter_only", "turn_of_month": .calendar
    case "steady_risk": .steady
    case "average_of_five": .blend
    default: nil
    }
}

/// Whether it holds now, and whether its timing could be luck.
public func pills(_ s: Strategy) -> [Pill] {
    let p = s.now.position
    let holds = p <= 0 ? Pill("In cash now", .quiet) : Pill(p >= 0.995 ? "Holding now" : "Holding \(max(1, Int((p * 100).rounded())))% now")
    let luck = switch s.verdict { case .beats: Pill("Unlikely to be luck"); case .maybe: Pill("Could be luck", .careful); case .no: Pill("No better for the risk", .quiet) }
    return [holds, luck]
}

/// "in 5 weeks", from a date to a later one.
public func away(_ days: Int) -> String {
    switch days { case 0: "today"; case 1: "tomorrow"; case ..<14: "in \(days) days"; case ..<60: "in \(Int((Double(days) / 7).rounded())) weeks"; default: "in \(Int((Double(days) / 30.4).rounded())) months" }
}

/// Facts worth seeing without opening the question, two at most. None says buy or sell, so none is green or red.
public func pills(_ r: TickerResult, _ topic: Topic, range: Int, today: String) -> [Pill] {
    let c = r.company, l = r.lately
    var out: [Pill] = []
    switch topic {
    case .lately:
        if l.high > l.low {
            if l.close >= l.high * 0.95 { out.append(Pill("Near its high")) } else if l.close <= l.low * 1.05 { out.append(Pill("Near its low")) }
        }
        if l.moveYear > 0 {
            let calm = l.move20 / l.moveYear
            if calm < 0.85 { out.append(Pill("Calmer than usual")) } else if calm > 1.15 { out.append(Pill("Wilder than usual", .careful)) }
        }
    case .what:
        let kinds = ["EQUITY": "A share", "ETF": "A fund", "MUTUALFUND": "A fund"]
        if let kind = kinds[r.kind] { out.append(Pill(kind)) }
        if c?.bank == true { out.append(Pill("A bank")) }
    case .healthy:
        if let profit = c?.years.first?.profit, profit < 0 { out.append(Pill("Loses money", .careful)) }
        if let q = c?.quarter, q.before > 0 { let g = percent(q.sales / q.before - 1); out.append(Pill(g == "0%" ? "Latest sales level" : "Latest sales \(g)")) }
    case .expensive:
        if c?.loss == true { out.append(Pill("No profit", .careful)) }
        else if let pe = c?.pe, let past = c?.years.compactMap(\.pe), past.count > 1 {
            let usual = past.reduce(0, +) / Double(past.count)
            out.append(Pill(pe > usual * 1.1 ? "Above its past" : pe < usual * 0.9 ? "Below its past" : "Like its past"))
        }
    case .ride:
        let x = r.ranges[range].ride
        if let swing = x.swing { out.append(Pill("Swings \(Int((swing * 100).rounded()))% a year", swing > 0.4 ? .careful : .lit)) }
        if x.back == nil, x.drop <= -0.05 { out.append(Pill("Not back yet")) }
    case .pay:
        if let y = c?.yield { out.append(y > 0 ? Pill("Pays \(String(format: "%.1f", y * 100))%") : Pill("Pays nothing", .quiet)) }
        if let share = c?.payout, share > 1 { out.append(Pill("More than it earns", .careful)) }
    case .coming:
        if let next = c?.next, let days = daysBetween(today, next.date), days >= 0 { out.append(Pill("Results \(away(days))", days <= 7 ? .careful : .lit)) }
    }
    return Array(out.prefix(2))
}
