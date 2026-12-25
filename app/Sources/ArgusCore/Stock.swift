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

public struct Metric: Sendable { public let name, value, sentence: String; public let help: String? }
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
public func priceText(_ v: Double, _ r: TickerResult) -> String { money(v, r.kind == "INDEX" ? "" : r.currency, cents: v < 10_000) }

/// A share without its sign or plus: "36%".
private func plain(_ v: Double) -> String { percent(abs(v)).replacingOccurrences(of: "+", with: "") }
private func fine(_ v: Double, _ digits: Int) -> String { String(format: "%.\(digits)f%%", v * 100) }

private struct Say {
    let r: TickerResult, range: Stretch, today: String
    var c: Company? { r.company }
    /// What a thousand is counted in: pounds for a share priced in pence.
    var coin: String { c?.currency ?? r.currency }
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
            Metric(name: "Trend (moving averages)", value: trend,
                   sentence: "The price is \(near) its average for the last 50 trading days (\(price(l.average50))) and \(far) its average for the last 200 (\(price(l.average200))).",
                   help: "Above both is usually called an uptrend, and below both a downtrend. It describes what has happened, not what comes next."),
            Metric(name: "Typical daily move", value: fine(l.move20, 1),
                   sentence: "\(thousand(1)) of it has moved about \(thousand(l.move20)) a day lately, up or down. Over the past year it was \(thousand(l.moveYear)).",
                   help: "Useful for judging how much a normal day could cost you. Sudden news can move it several times further."),
        ]
        if let v = l.volume {
            m.append(Metric(name: "Trading volume", value: v > 1.15 ? "Busier than usual" : v < 0.85 ? "Quieter than usual" : "About usual",
                            sentence: "The last 5 days traded \(plain(v)) of the normal amount for the 3 months before.",
                            help: "Volume is how many were bought and sold. A big move on high volume means more people took part. Holidays make it quiet."))
        }
        if l.high > l.low {
            m.append(Metric(name: "Place in its year", value: "\(plain((l.close - l.low) / (l.high - l.low))) of the way up",
                            sentence: "Its lowest close in the past year was \(price(l.low)) and its highest \(price(l.high)).",
                            help: "Near the top isn't the same as expensive, and near the bottom isn't the same as cheap."))
        }
        return ("\(percent(l.month)) in the last month", m)
    }

    // MARK: What is it?

    var what: (String, [Metric]) {
        let one = { (value: String, sentence: String) in (value, [Metric(name: "Type", value: value, sentence: sentence, help: nil)]) }
        switch r.kind {
        case "INDEX": return one("An index", "It measures a group of shares. You can't buy it, only funds that follow it.")
        case "CRYPTOCURRENCY": return one("A cryptocurrency", "It has no sales, profit or dividends to judge it by. The price is what people will pay.")
        case "FUTURE": return one("A future", "A contract to trade something at a set date and price. It isn't a share in a business.")
        case "CURRENCY": return one("A currency pair", "What one currency costs in another.")
        case "ETF", "MUTUALFUND":
            return (c?.category ?? "A fund", [Metric(name: "Kind of fund", value: c?.category ?? "A fund", sentence: "A fund: one purchase buys a slice of everything it holds.",
                                                      help: c?.category == nil ? nil : "The kind is Yahoo's label for what it holds. The fund's own site lists exactly what's inside.")])
        default: break
        }
        guard let c else { return ("", []) }
        var m: [Metric] = []
        if let industry = c.industry ?? c.sector {
            m.append(Metric(name: "Business", value: industry, sentence: c.about ?? c.sector.map { "\(r.name) is in \($0.lowercased())." } ?? "What \(r.name) does.",
                            help: "A share makes you part-owner. If you can't say how it makes money, find out first."))
        }
        if let size = c.size {
            m.append(Metric(name: "Size (market value)", value: bigMoney(size, coin), sentence: "What it would cost to buy every share at today's price.",
                            help: "Bigger companies tend to swing less and grow slower. Size alone doesn't make one safe."))
        }
        return (c.industry ?? c.sector ?? "", m)
    }

    // MARK: Is the business healthy?

    /// Each year's sales against the one before, newest first, for as long as both are known.
    private var growth: [Double] {
        let sales = (c?.years ?? []).map(\.sales)
        return Array(zip(sales, sales.dropFirst()).prefix { now, before in now != nil && (before ?? 0) > 0 }.map { $0! / $1! - 1 })
    }

    var healthy: (String, [Metric]) {
        guard share, let c, let year = last else { return ("", []) }
        var m: [Metric] = [], short = ""
        if let g = growth.first, let sales = year.sales, let before = c.years[1].sales {
            let past = growth.dropFirst().map(percent)
            short = percent(g) == "0%" ? "Sales about the same" : "Sales \(g > 0 ? "up" : "down") \(plain(g))"
            m.append(Metric(name: "Sales growth", value: percent(g), sentence: "It sold \(bigMoney(sales, books)) in the year to \(day(year.end)), against \(bigMoney(before, books)) the year before.",
                            help: "Compare a few years, because one can be a fluke." + (past.isEmpty ? "" : past.count == 1 ? " The year before was \(past[0])." : " The two years before were \(past[0]) and \(past[1]).")))
        }
        if let sales = year.sales, sales > 0, let profit = year.profit {
            let kept = money((abs(profit) / sales * 100).rounded(), books), hundred = money(100, books)
            m.append(Metric(name: "Profit margin", value: percent(profit / sales).replacingOccurrences(of: "+", with: ""),
                            sentence: profit < 0 ? "It lost \(kept) for every \(hundred) it sold." : "It keeps about \(kept) of every \(hundred) it sells, after all costs.",
                            help: "Margins differ a lot by business. Supermarkets keep very little. Compare similar companies."))
        }
        let profits = c.years.compactMap(\.profit)
        if let newest = year.profit {
            if profits.count > 1 {
                m.append(Metric(name: "Profit each year", value: bigMoney(newest, books), sentence: "\(profits.map { bigMoney($0, books) }.joined(separator: ", ")), newest first.",
                                help: "Profit is what's left after all costs. Steady or rising is a good sign. One odd year often has a one-off cause."))
            }
            if short.isEmpty { short = newest < 0 ? "Made a loss last year" : "Made \(bigMoney(newest, books)) last year" }
            else { short += newest < 0 ? ", but it lost money" : ", and it makes money" }
        }
        if c.bank {
            m.append(Metric(name: "Debt", value: "Not a useful number here", sentence: "Banks borrow to lend, so debt is their business. Look at profit each year instead.", help: nil))
        } else if let debt = c.debt, debt > 0, let spare = c.spare {
            if spare <= 0 {
                m.append(Metric(name: "Debt", value: bigMoney(debt, books), sentence: "It spends more cash than it brings in, so nothing is left over to repay this.",
                                help: "A company in this position has to borrow more, sell new shares or start making money. Check how much cash it has left."))
            } else {
                let months = max(1, Int((debt / spare * 12).rounded()))
                m.append(Metric(name: "Debt", value: months > 24 ? "\(Int((Double(months) / 12).rounded())) years to repay" : "\(months) month\(months == 1 ? "" : "s") to repay",
                                sentence: "It owes \(bigMoney(debt, books)) and has \(bigMoney(spare, books)) of spare cash coming in a year.",
                                help: "Spare cash is what's left after running and investing in the business (free cash flow). This assumes all of it went to the debt."))
            }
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
            m.append(Metric(name: "Price against profit (P/E)", value: "No number", sentence: "It made a loss, so there's no profit to compare the price with.",
                            help: "People buying it expect profit later. If that doesn't come, there's little to hold the price up."))
        } else if let pe = c.pe, pe > 0 {
            let paid = money(pe < 10 ? (pe * 10).rounded() / 10 : pe.rounded(), coin)
            short = "\(paid) for each \(one) of yearly profit"
            m.append(Metric(name: "Price against profit (P/E)", value: pe < 10 ? String(format: "%.1f", pe) : "\(Int(pe.rounded()))",
                            sentence: share ? "You pay about \(paid) for each \(one) \(r.name) earns in a year." : "You pay about \(paid) for each \(one) the companies inside it earn in a year.",
                            help: "High means buyers expect growth, with further to fall if it doesn't come. It misleads when profit is unusually high or low."))
        }
        let past = c.years.filter { $0.pe != nil || $0.loss }
        if past.contains(where: { $0.pe != nil }), let first = past.last, let last = past.first, past.count > 1 {
            m.append(Metric(name: "Its own past (P/E)", value: past.reversed().map { $0.pe.map { "\(Int($0.rounded()))" } ?? "loss" }.joined(separator: ", "),
                            sentence: "The same number at the end of its last \(past.count) financial years, \(first.end.prefix(4)) to \(last.end.prefix(4)).",
                            help: "Higher than its past means people are paying more for the same profit. They may be right or wrong."))
        }
        return (short.isEmpty ? "Only its past is known" : short, m)
    }

    // MARK: How rough is the ride?

    private var when: String {
        switch range.id { case "YTD": "this year"; case "1Y": "in the last year"; case "5Y": "in the last 5 years"; default: "since \(r.price.dates[0].prefix(4))" }
    }

    var ride: (String, [Metric]) {
        let x = range.ride
        var m: [Metric] = []
        if let top = x.top, let bottom = x.bottom {
            m.append(Metric(name: "Worst drop", value: percent(x.drop), sentence: "\(thousand(1)) put in at the high on \(day(top)) was down to \(thousand(1 + x.drop)) by \(day(bottom)).",
                            help: "Ask whether you'd have held on. The worst drop so far isn't a limit on the next one."))
            m.append(Metric(name: "Time to recover", value: x.back.map { span(top, $0) } ?? "Not yet",
                            sentence: x.back.map { "From that high until it got back there, on \(day($0))." } ?? "It hasn't got back to that high yet.",
                            help: "If you might need the money sooner than this, the drop matters more."))
        } else {
            m.append(Metric(name: "Worst drop", value: "None", sentence: "It never closed below an earlier high in this time.", help: "That's rare and won't last. Look at a longer date range."))
        }
        if let swing = x.swing {
            m.append(Metric(name: "Yearly swing (volatility)", value: plain(swing), sentence: "How much its return tends to vary in a year, going by \(range.id == "Max" ? "its whole history" : "this date range").",
                            help: "In about two years of three, expect to land within this much of its average. It counts rises and falls alike."))
        }
        if range.id != "Max", let all = r.ranges.last?.ride, let top = all.top {
            m.append(Metric(name: "Worst ever", value: percent(all.drop) + (all.back.map { ", back after \(span(top, $0))" } ?? ", not back yet"),
                            sentence: "The worst over its whole history, since \(r.price.dates[0].prefix(4)). It's the fall to picture before buying.", help: nil))
        }
        return (x.top == nil ? "Never below a high \(when)" : "Fell \(plain(x.drop)) at worst \(when)", m)
    }

    // MARK: Does it pay me?

    var pay: (String, [Metric]) {
        guard let c else { return ("", []) }
        var m: [Metric] = [], short = ""
        if let y = c.yield {
            if y > 0 {
                short = "About \(thousand(y)) a year for each \(thousand(1))"
                m.append(Metric(name: "Dividend yield", value: fine(y, 1), sentence: "\(thousand(1)) of it pays about \(thousand(y)) a year in cash.",
                                help: "Dividends aren't promised. A very high yield can be a warning: it rises when the price falls."))
                if let out = c.payout {
                    m.append(Metric(name: "Share of profit paid out", value: plain(out), sentence: "It hands out \(money((out * 100).rounded(), coin)) of each \(money(100, coin)) of profit.",
                                    help: "Close to or over 100% is hard to keep up, except for property trusts, which must pay out most of theirs. Low leaves room to grow."))
                }
            } else {
                short = "It doesn't pay one"
                m.append(Metric(name: "Dividend", value: "None", sentence: "It doesn't pay one. Any gain has to come from the price.", help: nil))
            }
        }
        if !share, let fee = c.fee {
            m.append(Metric(name: "Yearly fee", value: fine(fee, 2), sentence: "\(thousand(1)) in it costs about \(money((100_000 * fee).rounded() / 100, coin)) a year, taken out for you.",
                            help: "It comes out whether the fund rises or falls. Compare it with other funds that hold the same things."))
            if c.yield ?? 0 == 0 { short = "It costs \(fine(fee, 2)) a year" }
        }
        return (short, m)
    }

    // MARK: What's coming?

    var coming: (String, [Metric]) {
        guard share, let c else { return ("", []) }
        guard let next = c.next, (daysBetween(today, next.date) ?? -1) >= 0 else {
            return ("No date yet", [Metric(name: "Next results (earnings)", value: "Not known", sentence: "Yahoo has no date for the next results.", help: "Companies report every three or six months. The company's own site has the date first.")])
        }
        return ("Results \(next.estimate ? "around" : "on") \(day(next.date))",
                [Metric(name: "Next results (earnings)", value: day(next.date), sentence: "\(next.estimate ? "Yahoo's estimate, not confirmed." : "The date Yahoo gives.") Prices often jump on results, either way.",
                        help: "If you plan to hold for days, this date matters more than most numbers here.")])
    }
}
