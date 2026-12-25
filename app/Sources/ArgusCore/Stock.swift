import Foundation

/// How long someone might hold it. It only changes which question comes first.
public enum Horizon: String, CaseIterable, Sendable {
    case weeks, months, years, longer
    public var title: String { switch self { case .weeks: "Weeks"; case .months: "Months"; case .years: "1–5 years"; case .longer: "Over 5 years" } }
    public var order: [Topic] {
        switch self {
        case .weeks: [.lately, .coming, .ride, .what, .healthy, .expensive, .pay]
        case .months: [.lately, .ride, .healthy, .coming, .what, .expensive, .pay]
        case .years, .longer: [.what, .healthy, .expensive, .ride, .pay, .coming, .lately]
        }
    }
}

public enum Topic: String, CaseIterable, Sendable {
    case lately, what, healthy, expensive, ride, pay, coming
    public var title: String {
        switch self {
        case .lately: "What's it doing lately?"
        case .what: "What is it?"
        case .healthy: "Is the business healthy?"
        case .expensive: "Is it expensive?"
        case .ride: "How rough is the ride?"
        case .pay: "Does it pay me?"
        case .coming: "What's coming?"
        }
    }
}

/// `note` is all that's shown beside the value. The sentence and the help are behind a "?".
public struct Metric: Sendable {
    public let name, value: String
    public var note: String?
    public var figure: Figure?
    /// Waits under "More".
    public var extra = false
    /// The picture says the value better, so the value isn't written out.
    public var drawn = false
    public let sentence: String
    public let help: String?
}
public struct Chapter: Sendable, Identifiable { public let id: Topic; public let short: String; public let metrics: [Metric] }

/// The questions this ticker has answers to, in the order that suits the holding time. `range` is which date range the ride covers.
public func questions(_ r: TickerResult, range: Int, horizon: Horizon, today: String) -> [Chapter] {
    let say = Say(r: r, range: r.ranges[range], today: today)
    return horizon.order.compactMap { topic in
        let (short, metrics) = say.about(topic)
        return metrics.isEmpty ? nil : Chapter(id: topic, short: short, metrics: metrics)
    }
}

/// An index is in points, not money.
public func priceText(_ v: Double, _ r: TickerResult) -> String { priceText(v, kind: r.kind, currency: r.currency) }
public func priceText(_ v: Double, kind: String, currency: String) -> String { money(v, kind == "INDEX" ? "" : currency, digits: kind == "CURRENCY" && v < 10 ? 4 : v < 10_000 ? 2 : 0) }

/// What a thousand of it is counted in: pounds for a share priced in pence.
public func coin(_ r: TickerResult) -> String { r.company?.currency ?? wholes[r.currency] ?? r.currency }

/// A share without its sign or plus: "36%".
private func plain(_ v: Double) -> String { percent(abs(v)).replacingOccurrences(of: "+", with: "") }
private func fine(_ v: Double, _ digits: Int) -> String { String(format: "%.\(digits)f%%", v * 100) }

private func feeText(_ v: Double) -> String { (v * 100).formatted(.number.precision(.fractionLength(2...4)).locale(Locale(identifier: "en_US"))) + "%" }

/// Plain words for the commonest of Yahoo's labels.
private let kinds = [
    "Large Blend": "Large companies of all sorts", "Large Growth": "Large companies expected to grow fast", "Large Value": "Large companies that look cheap for their profit",
    "Mid-Cap Blend": "Medium-sized companies", "Small Blend": "Small companies", "Technology": "Technology companies", "Commodities Focused": "Raw materials, such as gold or oil",
]

private struct Say {
    let r: TickerResult, range: Stretch, today: String
    var c: Company? { r.company }
    var coin: String { ArgusCore.coin(r) }
    /// What the company's own totals are in.
    var books: String { c?.reportsIn ?? coin }
    var share: Bool { r.kind == "EQUITY" }
    func price(_ v: Double) -> String { priceText(v, r) }
    func thousand(_ v: Double) -> String { money((1000 * v).rounded(), coin) }
    var last: Company.Year? { c?.years.first }

    func about(_ topic: Topic) -> (String, [Metric]) {
        switch topic {
        case .lately: lately
        case .what: what
        case .healthy: healthy
        case .expensive: expensive
        case .ride: ride
        case .pay: pay
        case .coming: coming
        }
    }

    // MARK: What's it doing lately?

    private func against(_ average: Double) -> String {
        abs(r.lately.close / average - 1) < 0.01 ? "about level with" : r.lately.close > average ? "above" : "below"
    }

    var lately: (String, [Metric]) {
        let l = r.lately, near = against(l.average50), far = against(l.average200)
        let way = ["above": "up", "below": "down"]
        let trend = near == far ? near.prefix(1).uppercased() + near.dropFirst() + " both averages" : "Long trend \(way[far] ?? "flat"), recent trend \(way[near] ?? "flat")"
        var m = [
            Metric(name: "Trend (moving averages)", value: trend, note: "Further right is a higher price.",
                   figure: .dots(places([("Now", l.close, price(l.close)), ("50-day average", l.average50, price(l.average50)), ("200-day average", l.average200, price(l.average200))], narrowest: l.close * 0.1)),
                   sentence: "The price is \(near) its average for the last 50 trading days (\(price(l.average50))) and \(far) its average for the last 200 (\(price(l.average200))).",
                   help: "Above both is usually called an uptrend, and below both a downtrend. It describes what has happened, not what comes next."),
            Metric(name: "Typical daily move", value: fine(l.move20, 1), note: "Up or down, on \(thousand(1))",
                   figure: .bars(marks([("Lately", l.move20, thousand(l.move20)), ("Past year", l.moveYear, thousand(l.moveYear))], least: 0.02, main: 0)),
                   sentence: "\(thousand(1)) of it has moved about \(thousand(l.move20)) a day lately, up or down. Over the past year it was \(thousand(l.moveYear)).",
                   help: "Useful for judging how much a normal day could cost you. Sudden news can move it several times further."),
        ]
        if let v = l.volume {
            m.append(Metric(name: "Trading volume", value: v > 1.15 ? "Busier than usual" : v < 0.85 ? "Quieter than usual" : "About usual",
                            figure: .bars(marks([("Last 5 days", v, plain(v)), ("Usual", 1, "100%")], main: 0)), extra: true,
                            sentence: "The last 5 days traded \(plain(v)) of the normal amount for the 60 trading days before.",
                            help: "Volume is how much was bought and sold. A big move on high volume means more people took part. Holidays make it quiet."))
        }
        if l.high > l.low {
            let under = plain(1 - l.close / l.high)
            m.append(Metric(name: "Place in its year", value: l.close >= l.high || under == "0%" ? "At its high" : "\(under) below its high",
                            figure: .place(at: (l.close - l.low) / (l.high - l.low), low: price(l.low), high: price(l.high)),
                            sentence: "Its lowest close in the past year was \(price(l.low)) and its highest \(price(l.high)).",
                            help: "Near its high isn't the same as expensive, and far below isn't the same as cheap."))
        }
        return ("\(percent(l.month)) in the last month", m)
    }

    // MARK: What is it?

    var what: (String, [Metric]) {
        let one = { (value: String, note: String, sentence: String) in (value, [Metric(name: "Type", value: value, note: note, sentence: sentence, help: nil)]) }
        switch r.kind {
        case "INDEX": return one("An index", "You can't buy it, only funds that follow it.", "It measures a group of shares. You can't buy it, only funds that follow it.")
        case "CRYPTOCURRENCY": return one("A cryptocurrency", "No sales, profit or dividends to judge it by.", "It has no sales, profit or dividends to judge it by. The price is what people will pay.")
        case "FUTURE": return one("A future", "A contract, not a share in a business.", "A contract to trade something at a set date and price. It isn't a share in a business.")
        case "CURRENCY": return one("A currency pair", "What one currency costs in another.", "What one currency costs in another.")
        case "ETF", "MUTUALFUND":
            let kind = c?.category.map { kinds[$0] ?? $0 } ?? "A fund"
            var m = [Metric(name: "Kind of fund" + (c?.category.map { kinds[$0] == nil ? "" : " (\($0))" } ?? ""), value: kind, note: "A slice of everything it holds.", sentence: "One purchase buys a slice of everything it holds.",
                            help: (r.kind == "ETF" ? "An ETF is a fund you buy and sell like a share. " : "") + "The fund's own site lists exactly what's inside.")]
            let top = c?.holdings ?? []
            if top.count == 3 {
                let each = top.map { "\($0.name) \(plain($0.share))" }, sum = top.map(\.share).reduce(0, +)
                m.append(Metric(name: "Biggest holdings", value: "The top 3 are \(plain(top.map(\.share).reduce(0, +))) of it", note: each.joined(separator: ", "),
                                figure: sum <= 1 && top.allSatisfy { $0.share > 0 } ? .parts(top.map(\.share)) : nil, sentence: "\(each[0]), \(each[1]) and \(each[2]).",
                                help: "If you own these on their own too, you're relying on them twice."))
            }
            return (kind, m)
        default: break
        }
        guard let c else { return ("", []) }
        var m: [Metric] = []
        if let industry = c.industry ?? c.sector {
            m.append(Metric(name: "Business", value: industry, note: c.about ?? c.sector.map { "\(r.name) is in \($0.lowercased())." }, sentence: c.about ?? c.sector.map { "\(r.name) is in \($0.lowercased())." } ?? "What \(r.name) does.",
                            help: "A share makes you part-owner. If you can't say how it makes money, find out first."))
        }
        if let size = c.size {
            m.append(Metric(name: "Size (market value)", value: bigMoney(size, coin), note: "To buy every share", sentence: "What it would cost to buy every share at today's price.",
                            help: "Bigger companies tend to swing less and grow slower. Size alone doesn't make one safe."))
        }
        return (c.sector ?? c.industry ?? "", m)
    }

    // MARK: Is the business healthy?

    /// Each year's sales against the one before, newest first, for as long as both are known.
    private var growth: [Double] {
        let sales = (c?.years ?? []).map(\.sales)
        return Array(zip(sales, sales.dropFirst()).prefix { now, before in now != nil && (before ?? 0) > 0 }.map { $0! / $1! - 1 })
    }

    /// Businesses whose lending, building or buying Yahoo doesn't count as spending, or that borrow as part of the job.
    private var unclear: Bool { ["Financial Services", "Utilities"].contains(c?.sector) || c?.industry?.hasPrefix("REIT") == true }
    private var over: String { c?.spareTo.map { "the year to \(day($0))" } ?? "a year" }

    var healthy: (String, [Metric]) {
        guard share, let c, let year = last else { return ("", []) }
        var m: [Metric] = [], short = ""
        if let g = growth.first, let sales = year.sales, let before = c.years[1].sales {
            let past = growth.dropFirst().map(percent)
            short = percent(g) == "0%" ? "Sales about the same" : "Sales \(g > 0 ? "up" : "down") \(plain(g))"
            let known = c.years.reversed().map { ($0.end.prefix(4).description, $0.sales, $0.sales.map { bigMoney($0, books) } ?? "Not known") }
            m.append(Metric(name: "Sales growth", value: percent(g), note: "Year to \(day(year.end))",
                            figure: known.allSatisfy { ($0.1 ?? 0) >= 0 } ? .columns(marks(known, main: known.count - 1)) : nil, sentence: "It \(c.bank ? "took in" : "sold") \(bigMoney(sales, books)) in the year to \(day(year.end)), against \(bigMoney(before, books)) the year before.",
                            help: "Compare a few years, because one can be a fluke." + (past.isEmpty ? "" : past.count == 1 ? " The year before was \(past[0])." : " The two years before were \(past[0]) and \(past[1]).")))
        }
        if let q = c.quarter {
            m.append(Metric(name: "Latest results", value: percent(q.sales / q.before - 1), note: "\(q.months.map { "\($0) months" } ?? "Newest results") to \(day(q.end)), against a year before",
                            figure: q.sales >= 0 && q.before >= 0 ? .bars(marks([("Latest", q.sales, bigMoney(q.sales, books)), ("Year before", q.before, bigMoney(q.before, books))], main: 0)) : nil, sentence: "In \(q.months.map { "the \($0) months" } ?? "its newest results,") to \(day(q.end)) it \(c.bank ? "took in" : "sold") \(bigMoney(q.sales, books)), against \(bigMoney(q.before, books)) in the same months a year before.",
                            help: (q.end > year.end ? "This is fresher than the yearly number. " : "") + "If the two differ a lot, something has changed."))
        }
        if let sales = year.sales, sales > 0, let profit = year.profit {
            let kept = money((abs(profit) / sales * 100).rounded(), books), hundred = money(100, books)
            m.append(Metric(name: "Profit margin", value: percent(profit / sales).replacingOccurrences(of: "+", with: ""), note: profit < 0 ? "It lost money" : nil,
                            figure: .bars(marks([(profit < 0 ? "Lost" : "Kept", abs(profit) / sales * 100, kept), (c.bank ? "Took in" : "Sold", 100, hundred)], main: 0)),
                            sentence: profit < 0 ? "It lost \(kept) for every \(hundred) it sold." : "It keeps about \(kept) of every \(hundred) it \(c.bank ? "takes in" : "sells"), after all costs.",
                            help: "Margins differ a lot by business. Supermarkets keep very little. Compare similar companies."))
        }
        let profits = c.years.compactMap(\.profit)
        if let newest = year.profit {
            if profits.count > 1 {
                m.append(Metric(name: "Profit each year", value: bigMoney(newest, books), note: newest < 0 ? "A loss" : nil,
                                figure: .columns(marks(c.years.reversed().map { ($0.end.prefix(4).description, $0.profit, $0.profit.map { bigMoney($0, books) } ?? "Not known") }, main: c.years.count - 1)), sentence: "\(profits.map { bigMoney($0, books) }.joined(separator: ", ")), newest first.",
                                help: "Profit is what's left after all costs. Steady or rising is a good sign. One odd year often has a one-off cause."))
            }
            if short.isEmpty { short = newest < 0 ? "Made a loss last year" : "Made \(bigMoney(newest, books)) last year" }
            else { short += newest < 0 ? ", but it lost money" : ", and it makes money" }
        }
        if c.bank {
            m.append(Metric(name: "Debt", value: "Not a useful number here", note: "Borrowing is a bank's business.", sentence: "Banks borrow to lend, so debt is their business. Look at profit each year instead.", help: nil))
        } else if let debt = c.debt, debt > 0, unclear || (c.spare ?? 0) == 0 || c.spare! > 0 && debt / c.spare! > 30 {
            m.append(Metric(name: "Debt", value: "\(bigMoney(debt, books)) owed", note: "How long to repay isn't clear from Yahoo's figures.", sentence: "It owes \(bigMoney(debt, books))" + (c.cash.map { " and holds \(bigMoney($0, books)) in cash." } ?? "."),
                            help: "How long this would take to repay isn't clear from Yahoo's figures. Compare it with similar companies."))
        } else if !unclear, let spare = c.spare, spare < 0 {
            let losing = (year.profit ?? 0) < 0, months = min(600, (c.cash ?? 0) / -spare * 12)
            let left = months < 1 ? "Less than a month" : months < 1.5 ? "About 1 month" : months < 18 ? "About \(Int(months.rounded())) months" : months > 120 ? "Over 10 years" : "About \(Int((months / 12).rounded())) years"
            m.append(Metric(name: "Cash", value: losing && c.cash != nil ? "\(left) at this rate" : "Spends more than it brings in",
                            note: [losing ? "It's losing money." : (year.profit ?? -1) >= 0 ? "It makes a profit." : nil, c.debt.flatMap { $0 > 0 ? "It owes \(bigMoney($0, books))." : nil }].compactMap(\.self).joined(separator: " "),
                            figure: c.cash.map { .bars(marks([("Cash", $0, bigMoney($0, books)), ("Overspent in a year", -spare, bigMoney(-spare, books))], main: 0)) },
                            sentence: "It \(c.cash.map { "has \(bigMoney($0, books)) in cash, and " } ?? "")spent \(bigMoney(-spare, books)) more than it brought in over \(over)." + (c.debt.map { $0 > 0 ? " It owes \(bigMoney($0, books))." : "" } ?? ""),
                            help: losing ? "Before the cash runs out, it has to borrow, sell new shares or start making money." : "Profitable companies often do this while building. They borrow or sell new shares to cover it."))
        } else if let debt = c.debt, debt > 0, let spare = c.spare, spare > 0 {
            let months = max(1, Int((debt / spare * 12).rounded()))
            m.append(Metric(name: "Debt", value: months > 24 ? "\(Int((Double(months) / 12).rounded())) years to repay" : "\(months) month\(months == 1 ? "" : "s") to repay", note: "If all its spare cash went to it",
                            figure: .bars(marks([("Owes", debt, bigMoney(debt, books)), ("Spare in a year", spare, bigMoney(spare, books))], main: 0)),
                            sentence: "It owes \(bigMoney(debt, books)). Over \(over) it had \(bigMoney(spare, books)) left after running and investing in the business.",
                            help: "What's left is called free cash flow. This assumes all of it went to the debt." + (c.cash.map { " It also holds \(bigMoney($0, books)) in cash." } ?? "")))
        }
        if let s = c.shares {
            let since = s.since.prefix(4), size = plain(s.change)
            m.append(Metric(name: "Number of shares", value: size == "0%" ? "About the same" : "\(percent(s.change)) since \(since)",
                            note: size == "0%" ? nil : "Each one owns a \(s.change > 0 ? "smaller" : "bigger") slice.",
                            figure: size == "0%" ? nil : .bars(marks([("Now", 1 + s.change, "\(Int((100 * (1 + s.change)).rounded())) shares"), ("In \(since)", 1, "100 shares")], main: 0)), extra: s.change <= 0 || size == "0%",
                            sentence: size == "0%" ? "There are about as many as in \(since), so each one owns the same slice." : "There are \(size) \(s.change > 0 ? "more" : "fewer") than in \(since), so each one owns a \(s.change > 0 ? "smaller" : "bigger") slice of the business.",
                            help: "Companies sell new shares to raise money or pay staff, and buy shares back to have fewer."))
        }
        return (short, m)
    }

    // MARK: Is it expensive?

    var expensive: (String, [Metric]) {
        guard let c else { return ("", []) }
        let one = money(1, coin)
        var m: [Metric] = [], short = ""
        if c.loss {
            short = "No profit to compare with"
            m.append(Metric(name: "Price against profit (P/E)", value: "No number", note: "It made a loss.", sentence: "It made a loss, so there's no profit to compare the price with.",
                            help: "People buying it expect profit later. If that doesn't come, there's little to hold the price up."))
        } else if let pe = c.pe, pe > 0 {
            let paid = money(pe < 10 ? (pe * 10).rounded() / 10 : pe.rounded(), coin)
            short = "\(paid) for each \(one) of yearly profit"
            m.append(Metric(name: "Price against profit (P/E)", value: pe < 10 ? String(format: "%.1f", pe) : "\(Int(pe.rounded()))", note: "\(paid) for each \(one) of yearly profit\(share ? "" : ", of the companies inside it")",
                            sentence: share ? "You pay about \(paid) for each \(one) it earned in the last 12 months." : "You pay about \(paid) for each \(one) the companies inside it earned in the last 12 months.",
                            help: "A high number means buyers expect growth. Without it, the price may drop a lot. It misleads when profit is unusually high or low."))
        }
        let past = c.years.filter { $0.pe != nil || $0.loss }
        if past.contains(where: { $0.pe != nil }), let first = past.last, let last = past.first, past.count > 1 {
            m.append(Metric(name: "Its own past (P/E)", value: past.map { $0.pe.map { "\(Int($0.rounded()))" } ?? "loss" }.joined(separator: ", "),
                            figure: .columns(marks(past.reversed().map { ($0.end.prefix(4).description, $0.pe, $0.pe.map { "\(Int($0.rounded()))" } ?? "Loss") }
                                + [("Now", c.loss ? nil : c.pe, c.loss ? "Loss" : c.pe.map { "\(Int($0.rounded()))" } ?? "Not known")], main: past.count, apart: true)), drawn: true,
                            sentence: "The same number at the end of its last \(past.count) financial years, \(last.end.prefix(4)) back to \(first.end.prefix(4)).",
                            help: "If today's is higher, people are paying more for the same profit. If it's lower, less. They may be right or wrong."))
        }
        return (short.isEmpty ? "Only its past is known" : short, m)
    }

    // MARK: How rough is the ride?

    private var when: String {
        switch range.id { case "YTD": "this year"; case "1Y": "in the last year"; case "5Y": "in the last 5 years"; default: "since \(r.price.dates[0].prefix(4))" }
    }

    private var pays: Bool { ["EQUITY", "ETF", "MUTUALFUND"].contains(r.kind) }
    /// Said beside a fall that rests on a price Yahoo may have got wrong.
    private func doubt(_ x: Ride) -> String { x.jump.map { " It includes a one-day move on \(day($0)) that could be a mistake at Yahoo." } ?? "" }

    var ride: (String, [Metric]) {
        let x = range.ride, l = r.lately
        var m: [Metric] = []
        if let top = x.top, let bottom = x.bottom {
            m.append(Metric(name: "Worst drop", value: percent(x.drop), note: x.jump == nil ? nil : "It may include a mistake at Yahoo.",
                            figure: ArgusCore.dip(x, r.price, high: thousand(1), bottom: thousand(1 + x.drop)), sentence: "\(thousand(1)) put in at \(range.id != "Max" && top == r.price.dates[range.from] ? "the start of this range, \(day(top))," : "the high on \(day(top))") was down to \(thousand(1 + x.drop)) by \(day(bottom)).\(doubt(x))",
                            help: "Ask whether you'd have held on. The worst drop so far isn't a limit on the next one."))
            m.append(Metric(name: "Time to recover", value: x.back.map { span(top, $0) } ?? "Not yet", note: "From \(day(top))\(x.back.map { " to \(day($0))" } ?? "")",
                            sentence: x.back.map { "From \(day(top)) until it got back to where it was, on \(day($0))\(pays ? ", dividends included" : "")." } ?? "It's still below where it was on \(day(top)).",
                            help: "Money you may need soon can get stuck in a fall like this."))
        } else {
            m.append(Metric(name: "Worst drop", value: "None", note: "Try a longer date range.", sentence: "It never closed below an earlier high in this time.", help: "That's rare and won't last. Look at a longer date range."))
        }
        if let swing = x.swing {
            m.append(Metric(name: "Yearly swing (volatility)", value: plain(swing),
                            figure: .bars(marks([("This", swing, plain(swing)), ("Broad share fund, often", 0.175, "15–20%")], main: 0)), extra: true, sentence: "How much its return jumps around over a year, judged by its daily moves in \(range.id == "Max" ? "its whole history" : "this date range").",
                            help: "Bigger means a wilder ride. A broad share fund is often 15–20%. It counts rises and falls alike, and a real year can land well outside it."))
        }
        if l.badMonth < -0.0005 {
            m.append(Metric(name: "A bad month", value: percent(l.badMonth), note: "Or worse, 1 month in 10, over 5 years", sentence: "In 1 month in 10 over the last 5 years, \(thousand(1)) of it lost \(thousand(-l.badMonth)) or more.",
                            help: "Picture losing that much in a month. Would you keep it, or sell at the bottom?"))
        }
        if range.id != "Max", let all = r.ranges.last?.ride, let top = all.top {
            m.append(Metric(name: "Worst ever", value: percent(all.drop) + (all.back.map { ", back after \(span(top, $0))" } ?? ", not back yet"), note: "Since \(r.price.dates[0].prefix(4)).\(all.jump == nil ? " It can happen again." : " It may include a mistake at Yahoo.")",
                            figure: all.top == x.top && all.bottom == x.bottom ? nil : ArgusCore.dip(all, r.price, high: thousand(1), bottom: thousand(1 + all.drop)),
                            sentence: "The worst over its whole history, since \(r.price.dates[0].prefix(4)).\(all.jump == nil ? " It can happen again." : doubt(all))", help: nil))
        }
        return (x.top == nil ? "Never below a high \(when)" : "Fell \(plain(x.drop)) at worst \(when)\(range.id != "Max" && plain(r.ranges.last!.ride.drop) != plain(x.drop) ? ", \(plain(r.ranges.last!.ride.drop)) ever" : "")", m)
    }

    // MARK: Does it pay me?

    var pay: (String, [Metric]) {
        guard let c else { return ("", []) }
        var m: [Metric] = [], short = ""
        if let y = c.yield {
            if y > 0 {
                short = "About \(thousand(y)) a year for each \(thousand(1))"
                m.append(Metric(name: "Dividend yield", value: fine(y, 1), note: "About \(thousand(y)) a year on \(thousand(1))", sentence: "\(thousand(1)) of it pays about \(thousand(y)) a year in cash.",
                                help: "Dividends aren't promised. A very high yield can be a warning: it rises when the price falls."))
                if let out = c.payout {
                    m.append(Metric(name: "Share of profit paid out", value: plain(out),
                                    figure: out > 0 ? .bars(marks([("Paid out", out, money((out * 100).rounded(), coin)), ("Profit", 1, money(100, coin))], main: 0)) : nil, sentence: "It hands out \(money((out * 100).rounded(), coin)) of each \(money(100, coin)) of profit.",
                                    help: "Close to or over 100% is hard to keep up, except for property trusts, which must pay out most of theirs. Low leaves room to grow."))
                }
            } else {
                short = "No dividend"
                m.append(Metric(name: "Dividend", value: "None", note: "Any gain has to come from the price.", sentence: "It doesn't pay one. Any gain has to come from the price.", help: nil))
            }
        }
        if !share, let fee = c.fee {
            m.append(Metric(name: "Yearly fee", value: feeText(fee), note: "About \(money((100_000 * fee).rounded() / 100, coin)) a year on \(thousand(1))", sentence: "\(thousand(1)) in it costs about \(money((100_000 * fee).rounded() / 100, coin)) a year. It's taken from the fund, so you never see a bill.",
                            help: "It comes out whether the fund rises or falls. Compare it with other funds that hold the same things."))
            if c.yield ?? 0 == 0 { short = "It costs \(feeText(fee)) a year" }
        }
        return (short, m)
    }

    // MARK: What's coming?

    var coming: (String, [Metric]) {
        guard share, let c else { return ("", []) }
        guard let next = c.next, (daysBetween(today, next.date) ?? -1) >= 0 else {
            return ("No date yet", [Metric(name: "Next results (earnings)", value: "Not known", note: "Yahoo has no date yet.", sentence: "Yahoo has no date for the next results.", help: "Companies report every three or six months. The company's own site has the date first.")])
        }
        return ("Results \(next.estimate ? "around" : "on") \(day(next.date))",
                [Metric(name: "Next results (earnings)", value: day(next.date), note: (next.estimate ? "Yahoo's estimate, not confirmed." : "The date Yahoo gives.") + " Prices often jump, either way.",
                        figure: .ahead(days: daysBetween(today, next.date) ?? 0, estimate: next.estimate), sentence: "\(next.estimate ? "Yahoo's estimate, not confirmed." : "The date Yahoo gives.") It'll say what it sold and earned, and prices often jump, either way.",
                        help: "Holding only for weeks? Check this date first. The longer you hold, the less one report matters.")])
    }
}
