import Foundation
import Testing

@testable import ArgusCore

/// A small result file, with room to break it.
func sample(format: Int = 3, dates: Int = 3, worth: Int = 3, luck: String = "0.91", from: Int = 1, company: String = "null") -> String {
    let list = { (n: Int) in "[" + Array(repeating: "1.0", count: n).joined(separator: ",") + "]" }
    let m = #"{"risk":0.6,"money":7.2,"annual":0.07,"drop":-0.3}"#
    let ride = #"{"drop":-0.82,"top":"1994-01-03","bottom":"1995-01-30","back":"1999-02-01","swing":0.3}"#
    let ranges = zip(["YTD", "1Y", "5Y", "Max"], [from, 1, 1, 0]).map { #"{"id":"\#($0)","from":\#($1),"change":0.96,"ride":\#(ride)}"# }.joined(separator: ",")
    return """
    {"format":\(format),"ticker":"SPY","name":"S&P","kind":"ETF","currency":"USD","days":252,"cost":3,"years":33.9,"short":false,"notes":["n"],
     "from":"1995-01-30","through":"2026-12-22","ran":"2026-12-23T01:00:00.5+00:00",
     "dates":["1995-01-30","1995-01-31","1995-02-01"\(dates == 3 ? "" : ",\"x\"")],
     "price":{"dates":["1993-01-29","1995-01-30","1995-01-31","1995-02-01"],"close":[4,5,6,7]},
     "lately":{"close":7,"month":0.02,"average_50":6,"average_200":5,"move_20":0.01,"move_year":0.012,"volume":1.0,"low":4,"high":8},
     "ranges":[\(ranges)],"company":\(company),
     "hold":{"balance":\(list(3)),"measures":\(m)},
     "strategies":[{"id":"a","name":"A","description":"d","balance":\(list(worth)),"measures":\(m),"luck":\(luck),"promised":null,
       "verdict":"maybe luck","now":{"decided":"2026-12-22","position":1,"reason":"r"},"windows":[{"learned_from":"a","from":"b","to":"c","setting":"126 days","promised":1.4}]}],
     "failed":{"my_idea":"needs trading volume"}}
    """
}

func home(_ files: [String: String]) throws -> Home {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    for (path, text) in files {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }
    return Home(root)
}

@Test func readsAResult() throws {
    let r = try home(["tickers/SPY/result.json": sample()]).result("SPY")
    #expect(r.strategies[0].verdict == .maybe && r.strategies[0].windows.last?.setting == "126 days" && r.strategies[0].promised == nil)
    #expect(r.failed["my_idea"] != nil && r.hold.measures.drop == -0.3)
}

@Test func refusesWhatItCantTrust() throws {
    for bad in [sample(format: 1), sample(format: 2), sample(from: 4), sample(from: -1), sample(dates: 4), sample(worth: 2), "{", "{}"] {
        let h = try home(["tickers/SPY/result.json": bad])
        #expect(throws: (any Error).self) { try h.result("SPY") }
    }
    #expect(throws: (any Error).self) { try home([:]).result("SPY") }
    #expect(throws: (any Error).self) { try home(["x/result.json": sample()]).result("../x") }
}

@Test func readsTheList() throws {
    #expect(try home([:]).index() == nil)
    let i = try home(["tickers/index.json": #"{"tickers":[{"ticker":"SPY","name":"S&P","beats":0}],"tally":{"tested":66,"lucky":3,"expected":3.3}}"#]).index()
    #expect(i?.tickers.map(\.ticker) == ["SPY"] && i?.tally.tested == 66)
    #expect(throws: (any Error).self) { try home(["tickers/index.json": "no"]).index() }
}

@Test func goldIsOnNoExchange() {
    let menus = Menus(exchanges: ["All exchanges", "NYSE"], kinds: ["Everything", "Shares", "Commodities"], unlisted: ["Commodities"])
    #expect(settled(exchange: "NYSE", kind: "Commodities", menus: menus, changed: .kind) == ("All exchanges", "Commodities"))
    #expect(settled(exchange: "NYSE", kind: "Commodities", menus: menus, changed: .exchange) == ("NYSE", "Shares"))
    #expect(settled(exchange: "NYSE", kind: "Shares", menus: menus, changed: .kind) == ("NYSE", "Shares"))
}

@Test func wording() {
    #expect(percent(0.104) == "+10%" && percent(-0.553) == "−55%" && percent(-0.001) == "0%" && percent(12.5) == "+1,250%")
    #expect(score(0.5555) == "0.56")
    #expect(luckText(0.91) == "Its timing beat 91% of random tries. That isn't a 91% chance it works.")
    #expect(luckText(1).contains("beat 99%") && luckText(nil) == "It traded too little to tell skill from luck.")
    #expect(day("2026-12-02") == "2 Dec 2026" && day("junk") == "junk")
    #expect([Verdict.beats, .maybe, .no].map(\.word) == ["Smoother for the return, and unlikely to be luck", "Smoother for the return, but could be luck", "No better than holding"])
    #expect(failedLine("my_idea", "broke") == "My idea: broke")
    #expect(promisedText(1.1, 0.561) == "While learning it scored 1.10. When tested it scored 0.56.")
}

@Test func theTally() {
    #expect(tallyText(Tally(tested: 66, lucky: 3, expected: 3.3)) == "You've tested 66 combinations. 3 beat 95% of random timings. Luck alone would give about 3.")
    #expect(tallyText(Tally(tested: 1, lucky: 0, expected: 0.05)) == "You've tested 1 combination. 0 beat 95% of random timings. Luck alone would give less than 1.")
    #expect(tallyText(Tally(tested: 0, lucky: 0, expected: 0)) == nil)
}

@Test func bestReturnForRiskFirst() throws {
    var r = try home(["tickers/SPY/result.json": sample()]).result("SPY")
    var b = r.strategies[0]
    b.id = "b"
    b.measures.risk = 2
    r.strategies.append(b)
    #expect(ranked(r.strategies).map(\.id) == ["b", "a"])
}

@Test func thinningKeepsBothEnds() {
    let i = thinned(16_000, to: 900)
    #expect(i.first == 0 && i.last == 15_999 && i.count <= 901 && i == i.sorted())
    #expect(thinned(3, to: 900) == [0, 1, 2])
    #expect(thinned(0, to: 900) == [] && thinned(1, to: 900) == [0])
}

@Test func chartLines() {
    #expect(ticks(9_000, 250_000) == [10_000, 20_000, 50_000, 100_000, 200_000])
    for (low, high) in [(9_900.0, 10_200.0), (3_000, 40_000_000), (8_000, 16_000), (1, 1e9)] {
        let t = ticks(low, high)
        #expect((2...7).contains(t.count) && t.allSatisfy { $0 >= low && $0 <= high }, "\(low) \(high) \(t)")
    }
    // Bitcoin's few years need more than two lines.
    #expect(ticks(5_500, 46_000) == [7_000, 10_000, 15_000, 20_000, 30_000])
    #expect([500, 10_000, 2_500_000, 1_000_000, 9_950].map { short($0) } == ["500", "10k", "2.5M", "1M", "9.95k"])
    #expect([0.5, 0.01, 0.00002].map { short($0) } == ["0.5", "0.01", "0.00002"])
    #expect(percent(1e20).hasPrefix("+"))
}

@Test func testedEarlier() {
    let now = ISO8601DateFormatter().date(from: "2026-12-23T12:00:00Z")!
    #expect(earlierDay("2026-12-21T01:00:00.123456+00:00", now: now))
    #expect(!earlierDay("2026-12-23T11:59:00+00:00", now: now))
    #expect(earlierDay("rubbish", now: now))
    #expect(clean(" nvda\n") == "NVDA")
}

/// Foundation's own `bytes` fails this: an idle pipe (the search) holds up every other one (the test).
@Test(.timeLimit(.minutes(1))) func aQuietPipeDoesNotHoldUpAnother() async {
    let quiet = Pipe(), busy = Pipe()
    let idle = Task { for await _ in printed(quiet.fileHandleForReading) {} }
    try? await Task.sleep(for: .milliseconds(100))
    busy.fileHandleForWriting.write(Data("one\ntwo é\nlast".utf8))
    try? busy.fileHandleForWriting.close()
    let got = Task { var all: [String] = []; for await line in printed(busy.fileHandleForReading) { all.append(line) }; return all }
    let late = Task { try? await Task.sleep(for: .seconds(5)); try? quiet.fileHandleForWriting.close() }
    let began = Date()
    #expect(await got.value == ["one", "two é", "last"])
    #expect(Date().timeIntervalSince(began) < 2)
    late.cancel()
    try? quiet.fileHandleForWriting.close()
    await idle.value
}

@Test func everyJokeIsFilledInAndFits() {
    for (jokes, longest, least) in [(Jokes.greetings, 80, 60), (Jokes.waits, 45, 40)] {
        #expect(jokes.count >= least && Set(jokes.map(\.text)).count == jokes.count)
        for j in jokes { #expect(!j.text.contains { "{}".contains($0) } && j.text.count <= longest && j.text.first?.isLowercase == false, "\(j.text)") }
    }
}

@Test func noJokeComesTwiceUntilAllHaveBeenTold() {
    let all = Jokes.greetings
    var deck = Deck(all), told: [String] = []
    for i in 0..<all.count {
        if i == 20 { deck = Deck(all, seen: deck.seen) }     // the app was closed and opened
        told.append(deck.next())
    }
    #expect(Set(told).count == all.count)
    let kind = Dictionary(uniqueKeysWithValues: all.map { ($0.text, $0.template) })
    #expect(zip(told.prefix(30), told.dropFirst()).allSatisfy { kind[$0] != kind[$1] })
    #expect(deck.next() != told.last)
    // Jokes since rewritten are forgotten.
    #expect(!Deck(all, seen: ["gone"]).seen.contains("gone"))
}

@Test func theLastTestedComeFirst() throws {
    let h = try home(["tickers/A/result.json": "{}", "tickers/B/result.json": "{}"])
    for (t, age) in [("A", 50.0), ("B", 100)] {
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -age)], ofItemAtPath: h.url.appendingPathComponent("tickers/\(t)/result.json").path)
    }
    let all = ["B", "GONE", "A"].map { Listed(ticker: $0, name: $0, beats: 0) }
    #expect(h.recent(all).map(\.ticker) == ["A", "B", "GONE"])
}

@Test func linesStartAtThePrice() {
    let close = [10.0, 20, 30, 40]
    #expect(line([1, 2, 4], over: close, from: 2) == [30, 60])      // tested from day 1, shown from day 2
    #expect(line([1, 2, 4], over: close, from: 0) == [20, 40, 80])  // starts when its test does
    #expect(line([1, 0, 0], over: close, from: 2) == [])            // it lost everything before this
}

@Test func labels() {
    #expect(dateLabels(["2025-11-28", "2025-12-01", "2026-01-02", "2026-02-02"]).map(\.text) == ["Dec", "2026", "Feb"])
    #expect(dateLabels(["2023-12-29", "2024-01-02", "2025-01-02", "2026-03-02"]).map(\.text) == ["2024", "2025", "2026"])
    #expect(dateLabels([]).isEmpty)
}

@Test func theSidebarFits() {
    #expect(sidebarWidth(content: 868, wide: false) == 380 && sidebarWidth(content: 868, wide: true) == 380)
    #expect(sidebarWidth(content: 1248, wide: true) == 618)
}

@Test func howOld() {
    #expect(age(through: "2026-12-24", today: "2026-12-30") == ("As of 24 Dec 2026", false))
    #expect(age(through: "2026-12-24", today: "2026-12-31") == ("These figures are from 24 Dec 2026. Test again for newer ones.", true))
    #expect(span("2000-03-27", "2005-01-26") == "5 years" && span("2026-01-01", "2026-04-01") == "3 months" && span("2026-01-01", "2026-01-02") == "1 day")
}

@Test func amounts() {
    #expect(money(1000, "USD") == "$1,000" && money(10.48, "MYR") == "RM10.48" && money(303.9, "TWD") == "TWD 304" && money(0.945, "USD") == "$0.95")
    #expect(money(99.999, "USD") == "$100" && money(0.00002, "USD") == "$0.00002")
    #expect(bigMoney(5.02e12, "USD") == "$5.0 trillion" && bigMoney(4.68e9, "SGD") == "S$4.7 billion" && bigMoney(4.79e11, "USD") == "$479 billion")
    #expect(bigMoney(3.2e8, "GBP") == "£320 million" && bigMoney(-3.6e9, "USD") == "−$3.6 billion" && bigMoney(9.9999e11, "USD") == "$1.0 trillion")
}

@Test func howFarItCame() {
    let say = { (id: String, change: Double, since: String) in changeText(Stretch(id: id, from: 0, change: change, ride: Ride(drop: 0)), since: since, kind: "ETF") }
    #expect(changeText(Stretch(id: "1Y", from: 0, change: -0.44, ride: Ride(drop: 0)), since: "", kind: "CRYPTOCURRENCY") == "−44% over the last year")
    #expect(say("5Y", 0.96, "2021-12-24") == "+96% over the last 5 years, dividends included")
    #expect(say("1Y", 0.27, "2025-12-24") == "+27% over the last year, dividends included")
    #expect(say("YTD", 0.04, "2025-12-31") == "+4% so far in 2026, dividends included")
    #expect(say("Max", 343.7, "1980-12-12") == "345 times its price in 1980, dividends included")
    #expect(say("Max", -0.8, "2006-04-10") == "0.2 times its price in 2006, dividends included")
}

@Test func theLineOfTruth() throws {
    var r = try home(["tickers/SPY/result.json": sample()]).result("SPY")
    #expect(truth(r) == "None made more than just holding. 1 of 1 gave a smoother ride for the return.")      // both show 7%
    r.strategies += [r.strategies[0]]
    r.strategies[1].measures.annual = 0.09
    #expect(truth(r) == "1 of 2 made more than just holding. All 2 gave a smoother ride for the return.")
    r.strategies = []
    #expect(truth(r) == "No strategy could be tested here.")
}

@Test func smootherIsNotRicher() throws {
    var r = try home(["tickers/SPY/result.json": sample()]).result("SPY")
    #expect(against(r.strategies[0], r.hold) == "Smoother for the return, but could be luck. It made about the same: +7% a year.")
    r.strategies[0].measures.annual = 0.05
    #expect(against(r.strategies[0], r.hold).hasSuffix("It made less: +5% a year against +7%."))
}
