import Foundation
import Testing

@testable import ArgusCore

/// The engine's example, which both sides test against.
private func example(_ kind: String = "full") throws -> Compared {
    let root = (0..<4).reduce(URL(fileURLWithPath: #filePath)) { u, _ in u.deletingLastPathComponent() }
    let all = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("tests/examples/compare.json"))) as! [String: Any]
    return try JSONDecoder().decode(Compared.self, from: JSONSerialization.data(withJSONObject: all[kind]!))
}

private func row(_ c: Compared, _ name: String) throws -> CompareRow { try #require(c.rows.first { $0.name == name }) }

@Test func theQuestionAndTheHeadOfAnAnswer() throws {
    let asked = try JSONSerialization.jsonObject(with: JSONEncoder().encode(CompareAsk(id: 2, tickers: ["NVDA", "1155.KL"], currency: "MYR", range: "5Y"))) as! [String: Any]
    #expect(asked.keys.sorted() == ["currency", "id", "range", "tickers"] && asked["tickers"] as? [String] == ["NVDA", "1155.KL"])
    let head = { (s: String) in try JSONDecoder().decode(CompareHead.self, from: Data(s.utf8)) }
    #expect(try head(#"{"id":2,"trouble":null,"untested":["MU"]}"#).untested == ["MU"])
    #expect(try head(#"{"id":3,"trouble":"Two at least."}"#).trouble == "Two at least.")
}

@Test func theExampleIsRead() throws {
    let c = try example()
    #expect(c.id == 2 && c.converted && c.from == "2021-12-27" && c.to == "2026-12-24" && c.notes.count == 1 && c.rates.first?.rate == 4.1671)
    #expect(c.tickers.map(\.ticker) == ["NVDA", "1155.KL", "SPY"] && c.tickers[0].priceIn == 591.02 && c.tickers[1].growthIn == nil && c.tickers[0].line?.count == c.dates.count)
    #expect(c.tickers[2].company?.fee == 0.000945 && c.tickers[0].lately?.badMonth == -0.084 && c.tickers[0].page?.drop == -0.66)
    #expect(c.pairs?.all.count == 3 && c.pairs?.all[2].together == nil && c.grid?.hold == [4.1, 0.66, 0.61] && c.grid?.strategies[1].growth[1] == nil)
}

@Test func wordsForMovingTogether() {
    let said = [-0.5, -0.31, -0.3, 0, 0.29, 0.296, 0.3, 0.59, 0.6, 0.85, 0.86, 1].map(together)
    #expect(said == ["often opposite", "often opposite", "hardly", "hardly", "hardly", "somewhat", "somewhat", "somewhat", "often", "often", "nearly the same bet", "nearly the same bet"])
}

@Test func theRows() throws {
    let c = try example()
    #expect(c.rows.map(\.name) == ["Price", "Growth, own currency", "Growth, in MYR", "Worst drop", "Yearly swing", "A bad month", "Price against profit", "Dividend", "Debt", "Size"])
    #expect(c.rows.allSatisfy { $0.texts.count == 3 && $0.notes.count == 3 && !$0.help.isEmpty && !$0.spoken.isEmpty })
    #expect(try row(c, "Price").texts == ["$141.83 | RM591.02", "RM10.90", "$690.12 | RM2,875.80"])
    #expect(try row(c, "Growth, own currency").texts == ["+361%", "+71%", "+58%"])
    let converted = try row(c, "Growth, in MYR")
    #expect(converted.texts == ["+358%", "same", "+57%"] && converted.notes == ["dollar −1%", "already in MYR", "dollar −1%"] && converted.best == 0)
    #expect(try row(c, "Worst drop").texts == ["−66%", "−14%", "−24%"] && row(c, "Worst drop").notes[0] == "In MYR −64%" && row(c, "Worst drop").best == 1)
    #expect(try row(c, "Yearly swing").texts == ["52%", "13%", "17%"] && row(c, "Yearly swing").best == 1)
    // All three had the same bad month, so nobody is marked.
    #expect(try row(c, "A bad month").texts == ["−8%", "−8%", "−8%"] && row(c, "A bad month").best == nil)
    #expect(try row(c, "Price against profit").texts == ["38", "12", "27"] && row(c, "Price against profit").best == nil)
    #expect(try row(c, "Dividend").texts == ["0.0%", "5.6%", "1.1%"])
    #expect(try row(c, "Debt").texts == ["1 month to repay", "Not a useful number here", "Doesn't apply"])
    #expect(try row(c, "Size").texts == ["$3.4 trillion", "RM130 billion", "Doesn't apply"])
}

@Test func theHelpIsTheTickerPagesOwn() throws {
    let c = try example()
    #expect(try row(c, "Price against profit").help.contains { $0.hasPrefix("A high number means buyers expect growth.") })
    #expect(try row(c, "Price against profit").help.contains("NVDA: You pay about $38 for each $1 it earned in the last 12 months."))
    #expect(try row(c, "Yearly swing").help.contains { $0.contains("A broad share fund is often 15–20%.") })
    #expect(try row(c, "A bad month").help.contains("1155.KL: In 1 month in 10 over the last 5 years, RM1,000 of it lost RM84 or more."))
    #expect(try row(c, "Price").help.joined().contains("dividends") && row(c, "Growth, in MYR").help.joined().contains("each day"))
}

@Test func whatIsMissingIsSaidAndNeverZero() throws {
    var c = try example()
    c.tickers[0].company!.loss = true
    c.tickers[0].company!.pe = nil
    c.tickers[0].company!.yield = 0
    c.tickers[1].company = nil
    c.tickers[1].growth = nil
    c.tickers[2].kind = "CRYPTOCURRENCY"
    c.tickers[2].company = nil
    #expect(try row(c, "Price against profit").texts == ["No profit", "Not known", "Doesn't apply"])
    #expect(try row(c, "Dividend").texts == ["None", "Not known", "Doesn't apply"])
    #expect(try row(c, "Debt").texts[1...] == ["Not known", "Doesn't apply"])
    #expect(try row(c, "Size").texts[1...] == ["Not known", "Doesn't apply"])
    #expect(try row(c, "Growth, own currency").texts[1] == "Not known" && row(c, "Growth, in MYR").texts[1] == "Not known")
}

@Test func bestIsByWhatIsShown() throws {
    var c = try example()
    (c.tickers[0].growth, c.tickers[1].growth, c.tickers[2].growth) = (0.7101, 0.7149, 0.5)
    #expect(try row(c, "Growth, own currency").best == nil)      // both show +71%
    c.tickers[1].growth = 0.72
    #expect(try row(c, "Growth, own currency").best == 1)
    (c.tickers[0].growth, c.tickers[2].growth) = (nil, nil)
    #expect(try row(c, "Growth, own currency").best == nil)      // one figure beats nothing
    // Just holding, "same" counts with its own growth.
    c = try example()
    c.tickers[1].growth = 9
    #expect(try row(c, "Growth, in MYR").best == 1)
}

@Test func withNoRateThereIsNoSecondGrowth() throws {
    var c = try example()
    c.converted = false
    for i in c.tickers.indices { (c.tickers[i].priceIn, c.tickers[i].growthIn, c.tickers[i].dropIn, c.tickers[i].rate) = (nil, nil, nil, nil) }
    #expect(!c.rows.contains { $0.name == "Growth, in MYR" })
    #expect(try row(c, "Price").texts == ["$141.83", "RM10.90", "$690.12"] && row(c, "Worst drop").notes == [nil, nil, nil])
}

@Test func penceComesFirstThenTheComparisonPrice() throws {
    var c = try example()
    (c.tickers[0].currency, c.tickers[0].coin, c.tickers[0].price, c.tickers[0].priceIn) = ("GBp", "GBP", 512.5, 27.5)
    #expect(try row(c, "Price").texts[0] == "512.50p | RM27.50")
}

@Test func whyAPageSaysSomethingElse() throws {
    var c = try example()
    #expect(c.differences.isEmpty)
    c.tickers[1].page = .init(from: "2021-12-24", to: "2026-12-22", growth: 0.45, drop: -0.14)
    c.tickers[2].page!.growth = 0.5801        // shows the same
    #expect(c.differences == ["1155.KL's own page says +45% and −14%, because it covers 24 Dec 2021 to 22 Dec 2026."])
}

@Test func theGrid() throws {
    let grid = try #require(example().grid), rows = grid.rows
    #expect(rows.map(\.name) == ["Just holding", "Momentum", "Breakout"])
    #expect(rows[0].texts == ["+410%", "+66%", "+61%"] && rows[0].beat == [false, false, false])
    #expect(rows[1].texts == ["+460%", "+31%", "+66%"] && rows[1].beat == [true, false, true])
    #expect(rows[2].texts == ["+220%", "Not tested", "+40%"] && rows[2].beat == [false, false, false])
    #expect(grid.sentence == "Momentum did better than just holding on 2 of 3.")
    #expect(grid.luck.contains("5 tries") && grid.luck.contains("luck"))
}

@Test func theSentenceWithTiesAndNone() throws {
    var grid = try #require(example().grid)
    let like = { (name: String, growth: [Double?]) in Compared.Grid.Strategy(id: name.lowercased(), name: name, description: "", growth: growth) }
    let two: [Double?] = [9, 9, 0]
    grid.strategies = [like("A", two), like("B", two)]
    #expect(grid.sentence == "A and B did better than just holding on 2 of 3.")
    grid.strategies += [like("C", two), like("D", two)]
    #expect(grid.sentence == "4 strategies did better than just holding on 2 of 3.")
    grid.strategies = [like("A", [9, 0, 0]), like("B", [4.1001, 0.66, 0.6149])]      // the second shows the same as holding
    #expect(grid.sentence == "No strategy did better than just holding on more than one of them.")
}

@Test func theRateInWords() {
    #expect(Compared.Rate(currency: "USD", rate: 4.1671, date: "2026-12-24").said(in: "MYR") == "1 USD = 4.1671 MYR, 24 Dec 2026")
    #expect(Compared.Rate(currency: "JPY", rate: 0.027123, date: "2026-12-24").said(in: "MYR") == "1 JPY = 0.02712 MYR, 24 Dec 2026")
}

@Test func signsForTheNewCurrencies() {
    #expect(money(12, "CNY") == "CN¥12" && money(12, "JPY") == "¥12")
    #expect(money(1234.5, "ILA", digits: 2) == "1,234.50 agorot" && wholes["ILA"] == "ILS" && money(3, "ILS") == "₪3")
}

@Test func theBoldDropNeverArguesWithTheLineUnderIt() throws {
    var c = try example()
    (c.tickers[0].drop, c.tickers[0].dropIn) = (-0.64, -0.59)
    (c.tickers[1].drop, c.tickers[1].dropIn, c.tickers[1].coin) = (-0.58, -0.60, "USD")
    (c.tickers[2].drop, c.tickers[2].dropIn) = (-0.7, -0.7)
    #expect(try row(c, "Worst drop").best == nil)
    c.converted = false
    #expect(try row(c, "Worst drop").best == 1)
}

@Test func notesAreBrief() {
    #expect(brief("Uses prices from 3 January 2012: on 3 January 2012 the price moved more than 10 times in a day with no split.", on: "HOGS.L") == "HOGS.L: Uses prices from 3 Jan 2012, when the price moved more than 10 times in a day with no split.")
    #expect(brief("Uses prices from 4 May 2012: on 3 May 2012 the price moved.", on: "A") == "A: Uses prices from 4 May 2012: on 3 May 2012 the price moved.")
    #expect(brief("ZS=F is a future, whose price jumps.", on: "ZS=F") == "ZS=F is a future, whose price jumps.")
}

@Test func thePanelNeverTakesTheColumnsAway() {
    #expect(compareBeside(1200, 4) && compareBeside(1200, 2) && !compareBeside(836, 4) && compareBeside(836, 3))
    #expect(compareColumns(700, 3).label == 180 && compareColumns(300, 3).blocks && !compareColumns(700, 4).blocks)
    #expect(!compareColumns(796, 6).blocks && !compareColumns(747, 6).blocks && compareColumns(700, 6).blocks)      // six, in windows 900 and 851 wide
}

@Test func noSecondGrowthWhenAllAreInThatCurrency() throws {
    var c = try example()
    for i in c.tickers.indices { c.tickers[i].coin = "MYR" }
    #expect(!c.rows.contains { $0.name == "Growth, in MYR" })
}

@Test func theRanking() throws {
    let c = try example("rank"), rank = try #require(c.rank)
    let typical = c.ranked(by: nil)
    #expect(typical.map(\.ticker) == ["1155.KL", "U11.SI", "SPY", "AAPL", "MU", "NVDA", "TSLA"])       // the untested one last
    #expect(typical[0].above == "+1.0 points" && typical[1].above == "0.0 points" && typical[5].above == "−12.0 points" && typical[6].above == "Not tested")
    #expect(typical[0].hold == "+7%" && typical[0].stood == "1 of 2" && typical[6].stood == "Not tested")
    #expect(c.ranked(by: "breakout").map(\.ticker) == ["1155.KL", "U11.SI", "SPY", "AAPL", "MU", "NVDA", "TSLA"])
    #expect(rank.luck == "Seven tickers got 12 tries between them, so luck alone would make about 0.1 stand out at most. Two did, over all the years each was tested.")
    #expect(c.ranked(by: "momentum").first { $0.ticker == "1155.KL" }?.stood == "Yes" && c.ranked(by: "momentum").last?.stood == "Not tested")
    #expect(c.meaning(by: nil).hasPrefix("Just holding did better on 4 of 6.") && c.meaning(by: nil).contains("not that it's the best one to own"))
    #expect(c.meaning(by: "momentum").contains("First here means Momentum "))
    #expect(rank.luck(by: "momentum") == rank.luck + " Momentum stood out on 2 of 6." && rank.luck(by: nil) == rank.luck)
    var level = c
    level.rank?.typical = [0, -0.1, nil, -0.2, -0.3, -0.1, -0.1]
    #expect(level.meaning(by: nil).contains("the strategies came closest to holding"))
    var short = c
    short.tickers[1].notes = ["Only 6.4 years of prices, so these results are shaky."]
    #expect(short.ranked(by: nil)[0].doubt == "Only 6.4 years of prices" && typical[0].doubt == nil)
    var all = rank
    (all.tested, all.tries, all.expected, all.lucky) = (Array(repeating: 9, count: 8), 72, 0.72, 0)
    #expect(all.luck == "Eight tickers and nine strategies is 72 tries, so luck alone would make about 0.7 stand out at most. None did, over all the years each was tested.")
}

@Test func theViewFollowsTheNumber() throws {
    #expect(CompareView(4) == .full && CompareView(5) == .scan && CompareView(6) == .scan && CompareView(7) == .rank && CompareView(8) == .rank)
    #expect(CompareView(2).left == nil && CompareView(5).left!.contains("four") && CompareView(7).left!.contains("six"))
    #expect(try example().scanned.map(\.name) == ["Price", "Growth, own currency", "Growth, in MYR", "Worst drop"])
}

@Test func aCloseFromBeforeTheOthersIsDated() throws {
    var c = try example()
    let newest = (c.tickers.map(\.through) + c.rates.map(\.date)).max()!
    for i in c.tickers.indices { c.tickers[i].through = newest }
    #expect(try row(c, "Price").notes.allSatisfy { $0 == nil })
    c.tickers[1].through = "2026-12-18"
    #expect(try row(c, "Price").notes[1] == "On 18 Dec 2026")
}
