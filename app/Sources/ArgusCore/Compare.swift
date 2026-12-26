import Foundation

/// What the app asks `argus compare`.
public struct CompareAsk: Encodable, Sendable {
    public let id: Int, tickers: [String], currency, range: String
    public init(id: Int, tickers: [String], currency: String, range: String) { (self.id, self.tickers, self.currency, self.range) = (id, tickers, currency, range) }
}

/// The start of any answer: whose it is, what went wrong, and what has to be tested first.
public struct CompareHead: Decodable, Sendable {
    public let id: Int
    public let trouble: String?
    public let untested: [String]?
}

/// How much of a comparison there's room for.
public enum CompareView: Sendable {
    case full, scan, rank
    public static let most = 8
    public init(_ tickers: Int) { self = tickers <= 4 ? .full : tickers <= 6 ? .scan : .rank }
    /// What went, and how to get it back.
    public var left: String? {
        switch self {
        case .full: nil
        case .scan: "Five or six get a quick look. Take it down to four for company figures, how they move together, strategies and mixes."
        case .rank: "Seven or eight are ranked by how the strategies did. Take it down to six for the chart and prices, or four for mixes."
        }
    }
}

/// Two to eight tickers side by side. Every sum is the engine's, and a figure it doesn't have is nil.
public struct Compared: Decodable, Sendable {
    public struct Rate: Decodable, Sendable {
        public let currency: String
        public let rate: Double
        public let date: String
        public init(currency: String, rate: Double, date: String) { (self.currency, self.rate, self.date) = (currency, rate, date) }
    }
    /// What the ticker's own page says for this range.
    public struct Page: Decodable, Sendable {
        public var from, to: String
        public var growth, drop: Double
        public init(from: String, to: String, growth: Double, drop: Double) { (self.from, self.to, self.growth, self.drop) = (from, to, growth, drop) }
    }
    public struct Ticker: Decodable, Sendable {
        public var ticker, name, kind, currency, coin, through, ran: String
        public var price, priceIn, growth, growthIn, rate, drop, dropIn, swing: Double?
        public var line: [Double]?
        public var page: Page?
        public var lately: Lately?
        public var company: Company?
        public var notes: [String]
        enum CodingKeys: String, CodingKey { case ticker, name, kind, currency, coin, through, ran, price, priceIn = "price_in", growth, growthIn = "growth_in", rate, drop, dropIn = "drop_in", swing, line, page, lately, company, notes }
    }
    public struct Pair: Decodable, Sendable { public let a, b: String; public let weeks: Int; public let together: Double? }
    public struct Pairs: Decodable, Sendable { public let from: String; public let all: [Pair] }
    /// Which ticker the strategies did best on. The lists go in the tickers' order.
    public struct Rank: Decodable, Sendable {
        public struct Strategy: Decodable, Sendable, Identifiable {
            public var id, name: String
            /// Yearly growth above just holding, nil where it couldn't be tested.
            public var above: [Double?]
            /// Whether it beat 99% of random timings there, over all that ticker's years.
            public var stood: [Bool?]
        }
        public var years: Double
        public var hold, typical: [Double?]
        public var strategies: [Strategy]
        public var wins, tested: [Int]
        public var tries: Int
        public var expected: Double
        public var lucky: Int
    }
    public struct Grid: Decodable, Sendable {
        public struct Strategy: Decodable, Sendable, Identifiable {
            public var id, name, description: String
            /// One per ticker, nil where it couldn't be tested.
            public var growth: [Double?]
        }
        public var from: String
        public var note: String?
        public var hold: [Double?]
        public var strategies: [Strategy]
    }

    public var id: Int
    public var trouble: String?
    public var untested: [String]
    public var range, currency: String
    /// False when everything is in own currencies for want of a rate.
    public var converted: Bool
    public var from, to: String
    public var notes: [String]
    public var rates: [Rate]
    public var dates: [String]
    public var tickers: [Ticker]
    public var pairs: Pairs?
    public var grid: Grid?
    public var rank: Rank?
}

// MARK: In words

/// How two things' weeks go, from -1 to 1. Judged on the two decimals that are shown.
public func together(_ r: Double) -> String {
    let shown = (r * 100).rounded() / 100
    return shown < -0.3 ? "often opposite" : shown < 0.3 ? "hardly" : shown < 0.6 ? "somewhat" : shown <= 0.85 ? "often" : "nearly the same bet"
}

/// A currency as part of a sentence.
public func currencyWord(_ code: String) -> String {
    ["MYR": "ringgit", "USD": "dollar", "SGD": "Singapore dollar", "EUR": "euro", "GBP": "pound", "JPY": "yen", "AUD": "Australian dollar", "HKD": "Hong Kong dollar", "CNY": "yuan"][code] ?? code
}

extension Compared.Rate {
    /// "1 USD = 4.1671 MYR, 24 Dec 2026"
    public func said(in other: String) -> String {
        let number = FloatingPointFormatStyle<Double>(locale: Locale(identifier: "en_US")).grouping(.never)
        let value = rate >= 1 ? rate.formatted(number.precision(.fractionLength(4))) : rate.formatted(number.precision(.significantDigits(4)))
        return "1 \(currency) = \(value) \(other), \(day(date))"
    }
}

extension Compared.Pair {
    public var word: String {
        together.map(ArgusCore.together) ?? (weeks < 52 ? "Not enough shared weeks to say" : "One never moved, so there's nothing to say")
    }
    public var number: String? { together.map { score($0).replacingOccurrences(of: "-", with: "−") } }
}

/// One of the engine's notes about a ticker, short enough for a page with several.
public func brief(_ note: String, on ticker: String) -> String {
    let months = "January|February|March|April|May|June|July|August|September|October|November|December"
    var said = note.replacing(try! Regex("(\\d{1,2}) (\(months)) (\\d{4})")) { m in
        let parts = note[m.range].split(separator: " ")
        return "\(parts[0]) \(parts[1].prefix(3)) \(parts[2])"
    }
    // "Uses prices from 3 Jan 2012: on 3 Jan 2012 the price moved" says the day twice.
    if let m = said.firstMatch(of: /^(Uses prices from (.+?)): on (.+?) the price/), m.output.2 == m.output.3 { said = "\(m.output.1), when the price" + said[m.range.upperBound...] }
    return said.hasPrefix(ticker) ? said : "\(ticker): \(said)"
}

// MARK: The table

/// One row of the table: a text for each ticker, in the answer's order.
public struct CompareRow: Sendable {
    public let name: String
    /// The name as it's read aloud.
    public let spoken: String
    /// Said once under the name.
    public var aside: String?
    public var texts: [String]
    public var notes: [String?]
    /// The column that's best, by what's shown. Nil when two tie, or there's nothing to beat.
    public var best: Int?
    /// Behind the "?".
    public var help: [String]
}

/// The only unique best, by the rounded numbers on screen. `most` says whether higher is better.
private func best(_ values: [Double?], most: Bool = true) -> Int? {
    let shown = values.map { $0.map { ($0 * 100).rounded() * (most ? 1 : -1) } }, known = shown.compactMap(\.self)
    guard known.count > 1, let top = known.max(), known.count(where: { $0 == top }) == 1 else { return nil }
    return shown.firstIndex(of: top)
}

private let notKnown = "Not known", noUse = "Doesn't apply"

extension Compared {
    /// One ticker's facts as a ticker page, so the words, rounding and help are the page's own.
    private func page(_ t: Ticker) -> [Metric] {
        let none = Lately(close: 0, month: 0, average50: 0, average200: 0, move20: 0, moveYear: 0, badMonth: 0, volume: nil, low: 0, high: 0)
        // The made-up top and bottom are only there to get the "Worst drop" metric and its help.
        let stretch = Stretch(id: "5Y", from: 0, change: t.growth ?? 0, ride: Ride(drop: t.drop ?? 0, top: from, bottom: to, back: nil, jump: nil, swing: t.swing))
        let r = TickerResult(format: 4, ticker: t.ticker, name: t.name, kind: t.kind, currency: t.currency, from: from, through: t.through, ran: t.ran, years: 0, notes: [], dates: [from, to],
                             price: Price(dates: [from, to], close: [1, 1]), lately: t.lately ?? none, ranges: [stretch], company: t.company,
                             hold: Hold(balance: [], measures: Measures(risk: 0, money: 0, annual: 0, drop: 0), recent: nil), strategies: [], failed: [:])
        return questions(r, range: 0, horizon: .longer, today: to).flatMap(\.metrics)
    }

    public var rows: [CompareRow] {
        let pages = tickers.map { page($0) }
        let found = { (i: Int, name: String) in pages[i].first { $0.name == name } }
        let shares = ["EQUITY"], funds = ["EQUITY", "ETF", "MUTUALFUND"]
        /// The help of each ticker's metric, once, then each one's own sentence if it says something of its own.
        func help(_ names: [String], sentences: Bool = false) -> [String] {
            var out: [String] = []
            for i in tickers.indices {
                for name in names { if let x = found(i, name) { if sentences { out.append("\(tickers[i].ticker): \(x.sentence)") }; if let h = x.help, !out.contains(h) { out.append(h) } } }
            }
            // The tickers' sentences first, then what goes for all of them.
            return out.filter { o in tickers.contains { o.hasPrefix("\($0.ticker): ") } } + out.filter { o in !tickers.contains { o.hasPrefix("\($0.ticker): ") } }
        }
        func row(_ name: String, _ spoken: String, _ texts: [String], help: [String], aside: String? = nil, notes: [String?]? = nil, best: Int? = nil) -> CompareRow {
            CompareRow(name: name, spoken: spoken, aside: aside, texts: texts, notes: notes ?? tickers.map { _ in nil }, best: best, help: help)
        }
        /// "from 27 Dec 2021 to 24 Dec 2026"
        let period = "from \(day(from)) to \(day(to))", starting = "F" + period.dropFirst()
        let holding = "Growth counts dividends. Strategies, and just holding beside them, trade at the next day's open, so they can differ a little from it."

        // A close from days before the others, at the newest rate, would pass for today's.
        let newest = (tickers.map(\.through) + rates.map(\.date)).max() ?? to
        var out = [row("Price", "price", tickers.map { t in
            guard let price = t.price else { return notKnown }
            let own = priceText(price, kind: t.kind, currency: t.currency)
            return t.priceIn.map { "\(own) | \(priceText($0, kind: t.kind, currency: currency))" } ?? own
        }, help: ["The last close each one has, in its own currency." + (converted ? " The second figure is that in \(currency), at the newest rate." : ""), holding], notes: tickers.map { t in t.through < newest ? "On \(day(t.through))" : nil })]

        out.append(row("Growth, own currency", "growth in its own currency", tickers.map { $0.growth.map(percent) ?? notKnown },
                       help: ["\(starting), in the currency each one is priced in.", holding], aside: "Dividends included", best: best(tickers.map(\.growth))))
        let own = { (t: Ticker) in t.coin == currency }
        // With every one already in it, the row would only repeat the one above.
        if converted, !tickers.allSatisfy(own) {
            out.append(row("Growth, in \(currency)", "growth in \(currency)", tickers.map { own($0) ? ($0.growth == nil ? notKnown : "same") : $0.growthIn.map(percent) ?? notKnown },
                           help: ["\(starting): its own growth times the change in the exchange rate, each day at that day's own rate. Today's rate is only used for today's price.",
                                  "The small line says how much the other currency itself moved against the \(currencyWord(currency)). Growth that's only the currency isn't the stock's own."],
                           notes: tickers.map { t in own(t) ? "already in \(currency)" : t.rate.map { "\(currencyWord(t.coin)) \(percent($0))" } },
                           best: best(tickers.map { own($0) ? $0.growth : $0.growthIn })))
        }
        // Bold only when it's the mildest in both currencies, or the bold would argue with the line under it.
        let mild = best(tickers.map(\.drop)), mildIn = best(tickers.map { $0.coin == currency ? $0.drop : $0.dropIn })
        let mildest = !converted || mild == mildIn ? mild : nil
        out.append(row("Worst drop", "worst drop", tickers.map { t in t.drop.map { percent($0) == "0%" ? "None" : percent($0) } ?? notKnown },
                       help: ["The deepest fall from a high to the low after it, \(period), in its own currency."] + help(["Worst drop"]),
                       notes: tickers.map { t in t.dropIn.flatMap { d in t.drop.map(percent) == percent(d) ? nil : "In \(currency) \(percent(d))" } },
                       best: mildest))
        out.append(row("Yearly swing", "yearly swing", tickers.indices.map { found($0, "Yearly swing (volatility)")?.value ?? notKnown },
                       help: help(["Yearly swing (volatility)"]) + ["Judged \(period), in its own currency."], aside: "How much it jumps around, in its own currency",
                       best: best(tickers.map(\.swing), most: false)))
        // A month that was never lost is a mild one, not a missing one.
        out.append(row("A bad month", "a bad month", tickers.indices.map { tickers[$0].lately == nil ? notKnown : found($0, "A bad month")?.value ?? "No loss" },
                       help: help(["A bad month"], sentences: true), aside: "1 month in 10 was worse, over 5 years",
                       best: best(tickers.map { t in t.lately.map { min(0, $0.badMonth) } })))
        out.append(row("Price against profit", "price against profit", tickers.indices.map { i in
            if tickers[i].company?.loss == true { return "No profit" }
            return found(i, "Price against profit (P/E)")?.value ?? (funds.contains(tickers[i].kind) ? notKnown : noUse)
        }, help: ["What buyers pay for each 1 of yearly profit. Also called P/E."] + help(["Price against profit (P/E)"], sentences: true)))
        out.append(row("Dividend", "dividend", tickers.indices.map { i in
            guard funds.contains(tickers[i].kind) else { return noUse }
            return found(i, "Dividend yield")?.value ?? found(i, "Dividend")?.value ?? notKnown
        }, help: ["Cash paid out in a year, as a share of the price."] + help(["Dividend yield", "Dividend"], sentences: true)))
        out.append(row("Debt", "debt", tickers.indices.map { i in
            let t = tickers[i]
            guard shares.contains(t.kind) else { return noUse }
            if let x = found(i, "Debt") { return x.value }
            guard let c = t.company, let owed = c.debt else { return t.company?.bank == true ? "Not a useful number here" : notKnown }
            return owed > 0 ? "\(bigMoney(owed, c.reportsIn ?? c.currency ?? t.coin)) owed" : "None"
        }, help: ["What the company owes, and how long its spare cash would take to repay it."] + help(["Debt", "Cash"], sentences: true),
           notes: tickers.indices.map { found($0, "Cash") == nil ? nil : "It spends more than it brings in" }))
        out.append(row("Size", "size", tickers.indices.map { i in
            guard shares.contains(tickers[i].kind) else { return noUse }
            return found(i, "Size (market value)")?.value ?? notKnown
        }, help: help(["Size (market value)"]) + ["Each is in its own currency, so compare the currencies as well as the numbers."], aside: "To buy every share"))
        return out
    }

    /// Why a ticker's own page says something else, for each that does.
    public var differences: [String] {
        tickers.compactMap { t in
            guard let p = t.page, let growth = t.growth, let drop = t.drop, percent(p.growth) != percent(growth) || percent(p.drop) != percent(drop) else { return nil }
            return "\(t.ticker)'s own page says \(percent(p.growth)) and \(percent(p.drop)), because it covers \(day(p.from)) to \(day(p.to))."
        }
    }
}

// MARK: The ranking

/// One ticker in the ranking.
public struct RankRow: Sendable, Identifiable {
    public let id: Int
    public let ticker, name, above, hold, stood: String
    /// Why to doubt this one, in a few words.
    public let doubt: String?
}

extension Compared {
    /// The rows a quick look keeps.
    public var scanned: [CompareRow] { rows.filter { $0.name == "Price" || $0.name.hasPrefix("Growth") || $0.name == "Worst drop" } }

    /// Best first by one strategy, or by the typical one. Those that weren't tested come last.
    public func ranked(by strategy: String?) -> [RankRow] {
        guard let rank else { return [] }
        let one = rank.strategies.first { $0.id == strategy }, above = one?.above ?? rank.typical
        let order = tickers.indices.sorted { a, b in
            switch (above[a], above[b]) {
            case let (x?, y?): x == y ? a < b : x > y
            case (_?, nil): true
            case (nil, _?): false
            case (nil, nil): a < b
            }
        }
        return order.map { i in
            let none = above[i] == nil ? "Not tested" : "Not known"
            return RankRow(id: i, ticker: tickers[i].ticker, name: tickers[i].name, above: above[i].map(points) ?? "Not tested", hold: rank.hold[i].map(percent) ?? "Not known",
                    stood: one.map { $0.stood[i].map { $0 ? "Yes" : "No" } ?? none } ?? (rank.tested[i] == 0 ? none : "\(rank.wins[i]) of \(rank.tested[i])"),
                    // "Only 6.4 years of prices, so these results are shaky."
                    doubt: tickers[i].notes.first { $0.hasPrefix("Only ") && $0.contains("years of prices") }.map { String($0.prefix { $0 != "," }) })
        }
    }

    /// What the order does and doesn't mean, since the first in a list looks like the one to have.
    public func meaning(by strategy: String?) -> String {
        guard let rank else { return "" }
        let one = rank.strategies.first { $0.id == strategy }, who = one?.name ?? "the strategies"
        let above = (one?.above ?? rank.typical).compactMap(\.self), held = above.count { points($0).hasPrefix("−") }
        return "Just holding did better on \(held == 0 ? "none" : "\(held)") of \(above.count). First here means \(held == above.count ? "\(who) fell short by least" : above.contains { points($0).hasPrefix("+") } ? "\(who) beat holding by most" : "\(who) came closest to holding"), not that it's the best one to own."
    }
}

/// 0.044 becomes "+4.4 points".
private func points(_ v: Double) -> String {
    let shown = (v * 1000).rounded() / 10
    return "\(shown > 0 ? "+" : shown < 0 ? "−" : "")\(abs(shown).formatted(.number.precision(.fractionLength(1)).locale(Locale(identifier: "en_US")))) points"
}

extension Compared.Rank {
    /// The same, and how the one strategy picked did.
    public func luck(by strategy: String?) -> String {
        guard let one = strategies.first(where: { $0.id == strategy }) else { return luck }
        let known = one.stood.compactMap(\.self)
        return "\(luck) \(one.name) stood out on \(known.count { $0 }) of \(known.count)."
    }

    /// How many would stand out by chance.
    public var luck: String {
        let number = { (n: Int) in ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"].indices.contains(n) ? ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] : "\(n)" }
        let each = Set(tested), said = "\(number(tested.count)) tickers", tried = each.count == 1 && each.first! > 0 ? "\(said) and \(number(each.first!)) strategies is \(tries) tries" : "\(said) got \(tries) tries between them"
        let chance = expected.formatted(.number.precision(.fractionLength(1)).locale(Locale(identifier: "en_US")))
        return "\(tried.prefix(1).uppercased() + tried.dropFirst()), so luck alone would make about \(chance) stand out at most. \(lucky == 0 ? "None" : "\(number(lucky).prefix(1).uppercased() + number(lucky).dropFirst())") did, over all the years each was tested."
    }
}

// MARK: The strategies

/// Just holding or a strategy, across the tickers.
public struct StrategyRow: Sendable, Identifiable {
    public let id, name: String
    public let texts: [String]
    /// Whether it ended above just holding, as shown. It can still have lost money.
    public let beat: [Bool]
}

extension Compared.Grid {
    private func row(_ id: String, _ name: String, _ growth: [Double?]) -> StrategyRow {
        let shown = { (v: Double) in (v * 100).rounded() }
        return StrategyRow(id: id, name: name, texts: growth.map { $0.map(percent) ?? "Not tested" },
                       beat: zip(growth, hold).map { mine, held in mine.flatMap { m in held.map { shown(m) > shown($0) } } ?? false })
    }

    /// Just holding first.
    public var rows: [StrategyRow] { [row("hold", "Just holding", hold)] + strategies.map { row($0.id, $0.name, $0.growth) } }

    public var sentence: String {
        let all = rows.dropFirst().map { ($0.name, $0.beat.count { $0 }) }, most = all.map(\.1).max() ?? 0
        guard most > 1 else { return "No strategy did better than just holding on more than one of them." }
        let names = all.filter { $0.1 == most }.map(\.0), on = "did better than just holding on \(most) of \(hold.count)."
        return names.count == 1 ? "\(names[0]) \(on)" : names.count == 2 ? "\(names[0]) and \(names[1]) \(on)" : "\(names.count) strategies \(on)"
    }

    /// Why a good cell isn't much to go on.
    public var luck: String {
        let tries = strategies.reduce(0) { $0 + $1.growth.count { $0 != nil } }
        return "That's \(tries) tries across these tickers. Try that many and some will do better than just holding by luck alone."
    }
}
