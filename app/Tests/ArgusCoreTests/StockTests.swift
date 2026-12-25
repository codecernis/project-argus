import Foundation
import Testing

@testable import ArgusCore

let apple = """
{"date":"2026-12-25","currency":"USD","reports_in":"USD","sector":"Technology","industry":"Consumer Electronics","category":null,"size":5.02e12,"pe":38.49,"loss":false,
 "bank":false,"debt":9.4e10,"spare":1.06e11,"spare_to":"2026-09-30","cash":5.6e10,"shares":{"since":"2023-09-30","change":-0.066},"quarter":{"end":"2026-09-30","sales":1.145e11,"before":1.025e11,"months":3},"holdings":[],"yield":0.0031,"payout":0.118,"fee":null,"next":{"date":"2027-01-28","estimate":true},
 "years":[{"end":"2026-09-30","sales":4.79e11,"profit":1.32e11,"pe":37.1,"loss":false},{"end":"2025-09-30","sales":4.16e11,"profit":1.12e11,"pe":34.1,"loss":false},
          {"end":"2024-09-30","sales":3.91e11,"profit":9.37e10,"pe":38.3,"loss":false},{"end":"2023-09-30","sales":3.83e11,"profit":9.7e10,"pe":27.9,"loss":false}]}
"""

func stock(_ kind: String = "EQUITY", company: String = apple, _ change: (inout TickerResult) -> Void = { _ in }) throws -> TickerResult {
    var r = try home(["tickers/SPY/result.json": sample(company: company)]).result("SPY")
    r.kind = kind
    change(&r)
    return r
}

func asked(_ r: TickerResult, range: Int = 2, _ horizon: Horizon = .longer) -> [Chapter] { questions(r, range: range, horizon: horizon, today: "2026-12-25") }
func metric(_ r: TickerResult, _ name: String, range: Int = 2) -> Metric? { asked(r, range: range).flatMap(\.metrics).first { $0.name.hasPrefix(name) } }

func loss() throws -> TickerResult {
    try stock {
        $0.company!.loss = true; $0.company!.pe = nil; $0.company!.spare = -2.5e9; $0.company!.cash = 5.5e9; $0.company!.shares!.change = 0.34
        $0.company!.years[0].sales = 5.387e9; $0.company!.years[0].profit = -2.478e9; $0.company!.years[0].pe = nil; $0.company!.years[0].loss = true
    }
}
func bank() throws -> TickerResult { try stock { $0.company!.bank = true; $0.company!.spare = nil; $0.company!.quarter = nil; for i in 0..<4 { $0.company!.years[i].sales = nil } } }
func pence() throws -> TickerResult { try stock { $0.currency = "GBp"; $0.company!.currency = "GBP"; $0.company!.reportsIn = "USD"; for i in 0..<4 { $0.company!.years[i].pe = nil } } }
func fund() throws -> TickerResult {
    try stock("ETF") { $0.company!.category = "Large Blend"; $0.company!.years = []; $0.company!.fee = 0.000945; $0.company!.next = nil; $0.company!.payout = nil; $0.company!.debt = nil
        $0.company!.holdings = [.init(name: "Apple Inc", share: 0.0815), .init(name: "NVIDIA Corp", share: 0.0582), .init(name: "Microsoft Corp", share: 0.057)] }
}

@Test func whatEachHoldingTimePutsFirst() throws {
    #expect(try asked(stock(), .weeks).map(\.id) == [.lately, .coming, .ride, .what, .healthy, .expensive, .pay])
    #expect(try asked(stock(), .months).map(\.id) == [.lately, .ride, .healthy, .coming, .what, .expensive, .pay])
    #expect(try asked(stock()).map(\.id) == [.what, .healthy, .expensive, .ride, .pay, .coming, .lately])
    #expect(Horizon.allCases.allSatisfy { Set($0.order) == Set(Topic.allCases) && $0.order.count == 7 })
}

@Test func aShare() throws {
    let r = try stock()
    #expect(metric(r, "Price against")?.value == "38" && metric(r, "Price against")?.sentence == "You pay about $38 for each $1 it earned in the last 12 months.")
    #expect(metric(r, "Its own past")?.value == "37, 34, 38, 28")
    #expect(metric(r, "Sales growth")?.value == "+15%" && metric(r, "Sales growth")!.help!.contains("were +6% and +2%"))
    #expect(metric(r, "Profit margin")?.sentence == "It keeps about $28 of every $100 it sells, after all costs.")
    #expect(metric(r, "Profit each")?.sentence == "$132 billion, $112 billion, $93.7 billion, $97.0 billion, newest first.")
    #expect(metric(r, "Latest results")?.value == "+12%" && metric(r, "Latest results")!.sentence.hasPrefix("In the 3 months to 30 Sep 2026 it sold $114 billion"))
    #expect(try !metric(r, "Latest results")!.help!.contains("fresher") && metric(stock { $0.company!.years[0].end = "2025-12-31" }, "Latest results")!.help!.contains("fresher"))
    #expect(metric(r, "Number of shares")?.value == "−7% since 2023" && metric(r, "Number of shares")!.sentence.contains("bigger slice"))
    #expect(metric(r, "Debt")?.value == "11 months to repay" && metric(r, "Size")?.value == "$5.0 trillion")
    #expect(metric(r, "Dividend yield")?.sentence == "$1,000 of it pays about $3 a year in cash.")
    #expect(metric(r, "Next results")?.value == "28 Jan 2027")
    #expect(metric(try stock { $0.company!.spare = 2.35e10 }, "Debt")?.value == "4 years to repay")
}

@Test func aLoss() throws {
    let r = try loss()
    #expect(metric(r, "Price against")?.value == "No number" && metric(r, "Its own past")?.value == "loss, 34, 38, 28")
    #expect(metric(r, "Profit margin")?.sentence == "It lost $46 for every $100 it sold." && metric(r, "Profit margin")?.value == "−46%")
    #expect(metric(r, "Cash")?.value == "About 2 years at this rate" && metric(r, "Debt") == nil)
    #expect(metric(r, "Cash")?.sentence == "It has $5.5 billion in cash, and spent $2.5 billion more than it brought in over the year to 30 Sep 2026. It owes $94.0 billion.")
    #expect(metric(r, "Number of shares")!.sentence.contains("smaller slice"))
    #expect(metric(try stock { $0.company!.loss = true; $0.company!.years[0].profit = -1; $0.company!.spare = -1e10; $0.company!.cash = 1e8 }, "Cash")?.value == "Less than a month at this rate")
    #expect(metric(try stock { $0.company!.loss = true; $0.company!.years[0].profit = -1; $0.company!.spare = -1.2e10; $0.company!.cash = 1e9 }, "Cash")?.value == "About 1 month at this rate")
    // One that makes a profit, or doesn't say, is never told to start.
    let builder = try stock { $0.company!.spare = -2e10 }
    #expect(metric(builder, "Cash")?.value == "Spends more than it brings in" && !metric(builder, "Cash")!.help!.contains("start making money"))
    #expect(asked(r).first { $0.id == .expensive }?.short == "No profit to compare with")
}

@Test func debtThatRepayingSaysLittleAbout() throws {
    for change in [{ $0.company!.sector = "Utilities" }, { $0.company!.industry = "REIT - Retail" }, { $0.company!.sector = "Financial Services" }, { $0.company!.spare = 1e9 }] as [(inout TickerResult) -> Void] {
        #expect(metric(try stock("EQUITY", change), "Debt")?.value == "$94.0 billion owed")
    }
    #expect(metric(try stock { $0.company!.sector = "Utilities"; $0.company!.spare = -1e9 }, "Cash") == nil)
}

@Test func aBank() throws {
    let r = try bank()
    #expect(metric(r, "Debt")?.value == "Not a useful number here" && metric(r, "Sales") == nil && metric(r, "Profit margin") == nil && metric(r, "Profit each") != nil)
    #expect(asked(r).first { $0.id == .healthy }?.short == "Made $132 billion last year")
}

@Test func anotherCurrency() throws {
    let r = try stock { $0.company!.reportsIn = "TWD"; for i in 0..<4 { $0.company!.years[i].pe = nil } }
    #expect(metric(r, "Sales growth")!.sentence.contains("TWD 479 billion") && metric(r, "Size")?.value == "$5.0 trillion" && metric(r, "Its own past") == nil)
}

@Test func inPence() throws {
    let r = try pence()
    #expect(metric(r, "Size")?.value == "£5.0 trillion" && metric(r, "Worst drop")!.sentence.hasPrefix("£1,000") && metric(r, "Trend")!.sentence.contains("6.00p"))
}

@Test func inUSCents() throws {
    let r = try stock("FUTURE", company: "null") { $0.currency = "USX" }
    #expect(priceText(1279.25, r) == "1,279.25¢" && metric(r, "Worst drop")!.sentence.hasPrefix("$1,000"))
}

@Test func aFund() throws {
    let r = try fund()
    #expect(Set(asked(r).map(\.id)) == [.what, .expensive, .ride, .pay, .lately])
    #expect(metric(r, "Yearly fee")?.sentence == "$1,000 in it costs about $0.95 a year. It's taken from the fund, so you never see a bill." && metric(r, "Yearly fee")?.value == "0.0945%")
    #expect(metric(r, "Biggest holdings")?.sentence == "Apple Inc 8%, NVIDIA Corp 6% and Microsoft Corp 6%." && metric(r, "Biggest holdings")?.value == "The top 3 are 20% of it")
    #expect(metric(r, "Kind of fund")?.value == "Large companies of all sorts")
    #expect(metric(r, "Price against")!.sentence.contains("the companies inside it"))
}

@Test func theRest() throws {
    for kind in ["INDEX", "CRYPTOCURRENCY", "FUTURE", "CURRENCY"] { #expect(try asked(stock(kind, company: "null")).map(\.id) == [.what, .ride, .lately], "\(kind)") }
    #expect(try asked(stock(company: "null")).map(\.id) == [.ride, .lately])        // a share, when Yahoo said nothing
}

@Test func theRideFollowsTheRange() throws {
    let r = try stock { $0.ranges[0].ride.drop = -0.1 }
    #expect(metric(r, "Worst drop", range: 0)?.value == "−10%" && metric(r, "Worst ever", range: 0)?.value == "−82%, back after 5 years")
    #expect(metric(r, "Worst drop", range: 3)?.value == "−82%" && metric(r, "Worst ever", range: 3) == nil)
    #expect(metric(try stock { $0.ranges[3].ride.jump = "1994-07-01" }, "Worst ever")!.sentence.contains("could be a mistake at Yahoo"))
    let early = try stock { $0.ranges[2].ride.top = $0.price.dates[1] }
    #expect(metric(early, "Worst drop")!.sentence.hasPrefix("$1,000 put in at the start of this range, 30 Jan 1995, was"))
    #expect(metric(r, "A bad month")?.sentence == "In 1 month in 10 over the last 5 years, $1,000 of it lost $144 or more.")
    #expect(metric(try stock { $0.lately.badMonth = 0.01 }, "A bad month") == nil)
    #expect(metric(r, "Worst drop")?.sentence == "$1,000 put in at the high on 3 Jan 1994 was down to $180 by 30 Jan 1995.")
}

@Test func neverFellAndNeverBack() throws {
    let r = try stock { $0.ranges[0].ride = Ride(drop: 0); $0.ranges[1].ride.back = nil }
    #expect(metric(r, "Worst drop", range: 0)?.value == "None" && metric(r, "Time to", range: 0) == nil && metric(r, "Yearly swing", range: 0) == nil)
    #expect(metric(r, "Time to", range: 1)?.value == "Not yet")
}

@Test func resultsAlreadyOut() throws {
    #expect(metric(try stock { $0.company!.next!.date = "2026-12-24" }, "Next results")?.value == "Not known")
    #expect(metric(try stock { $0.company!.next!.date = "2026-12-25" }, "Next results")?.value == "25 Dec 2026")
}

@Test func trends() throws {
    let say = { (near: Double, far: Double) in metric(try stock { $0.lately.average50 = near; $0.lately.average200 = far }, "Trend")!.value }
    #expect(try say(6, 5) == "Above both averages" && say(8, 9) == "Below both averages" && say(7.01, 7) == "About level with both averages")
    #expect(try say(8, 5) == "Long trend up, recent trend down" && say(7, 9) == "Long trend down, recent trend flat")
    for (v, word) in [(1.2, "Busier than usual"), (0.8, "Quieter than usual"), (1.0, "About usual")] { #expect(try metric(stock { $0.lately.volume = v }, "Trading")?.value == word) }
    #expect(try metric(stock { $0.lately.volume = nil }, "Trading") == nil)
}

@Test func smallCurrencyPrices() throws {
    let r = try stock("CURRENCY", company: "null") { $0.lately.high = 1.2047; $0.lately.low = 1.1021; $0.lately.close = 1.1412 }
    #expect(metric(r, "Place in")?.value == "5% below its high" && metric(r, "Place in")!.sentence.contains("$1.1021"))
    #expect(metric(try stock { $0.lately.close = $0.lately.high }, "Place in")?.value == "At its high")
}

@Test func shortAndPlain() throws {
    for r in try [stock(), loss(), bank(), pence(), fund(), stock("INDEX", company: "null"), stock("CRYPTOCURRENCY", company: "null")] {
        for range in 0..<4 {
            for q in asked(r, range: range) {
                #expect(!q.short.isEmpty)
                for m in q.metrics {
                    let words = (m.sentence + " " + (m.help ?? "")).split(separator: " ")
                    #expect(words.count <= 60, "\(m.name): \(words.count) words")
                    for bad in ["nan", "inf", "nil", "Optional"] { #expect(!(m.value + m.sentence).split(separator: " ").contains { $0 == bad }, "\(m.name)") }
                }
            }
        }
    }
}
