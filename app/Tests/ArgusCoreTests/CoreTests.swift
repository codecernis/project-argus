import Foundation
import Testing

@testable import ArgusCore

@Test func sumsByHand() {
    // +10%, -50%, +20%, as in the engine's own test
    let s = sums([1, 1.1, 0.55, 0.66], held: [1, 1, 0.5, 0.5], from: 0, to: 3, days: 3)
    #expect(abs(s.money + 0.34) < 1e-12 && abs(s.annual + 0.34) < 1e-12 && abs(s.drop + 0.5) < 1e-12)
    let mean = -0.2 / 3, spread = (((0.1 - mean) * (0.1 - mean) + (-0.5 - mean) * (-0.5 - mean) + (0.2 - mean) * (0.2 - mean)) / 2).squareRoot()
    #expect(abs(s.risk - mean / spread * 3.0.squareRoot()) < 1e-12)
    #expect(abs(s.invested - 2.5 / 3) < 1e-12 && s.trades == 2)
}

@Test func aStretchStartsFresh() {
    let s = sums([1, 2, 1, 1.5, 3], held: [1, 1, 1, 1, 1], from: 2, to: 4, days: 252)
    #expect(s.money == 2 && s.drop == 0 && s.trades == 1)
}

@Test func tooShortIsZeroNotACrash() {
    #expect(sums([1], held: [1], from: 0, to: 0, days: 252).money == 0)
    #expect(sums([1, 1, 1], held: [0, 0, 0], from: 0, to: 2, days: 252).risk == 0)
}

@Test func periods() {
    #expect(Span.all.start(last: 5000, days: 252) == 0)
    #expect(Span.one.start(last: 5000, days: 252) == 4748)
    #expect(Span.ten.start(last: 1000, days: 252) == 0)
}

@Test func dropsAndGrowth() {
    #expect(drops([1, 2, 1, 4], from: 1) == [0, -0.5, 0])
    #expect(growth([1, 2, 1], from: 1) == [10_000, 5_000])
}

@Test func strongAndWeakQuarters() {
    let got = moods([1, 1, 1, 1], hold: [1, 1.1, 0.88, 0.89], from: 0, to: 3, days: 4)
    #expect(got.map(\.quarters) == [1, 1, 1])
    #expect(abs(got[0].gap + 0.1) < 1e-12 && abs(got[1].gap - 0.2) < 1e-12)
}

@Test func atMostFour() {
    var p = Picks(["a", "b", "c", "d", "e"])
    #expect(p.ids == ["a", "b", "c", "d"])
    p.toggle("e")
    #expect(!p.ids.contains("e"))
    p.include("e")
    #expect(p.ids == ["a", "b", "c", "e"])
    p.toggle("a")
    #expect(p.ids == ["b", "c", "e"])
    p.keep(only: ["c"])
    #expect(p.ids == ["c"])
}

@Test func refreshOnceADay() {
    func need(_ checked: String, at now: String = "2026-12-21T15:00:00Z", _ problems: [String: String] = [:]) -> Bool {
        needsRefresh(Status(checked: checked, problems: problems), assets: 2, now: ISO8601DateFormatter().date(from: now)!)
    }
    #expect(needsRefresh(nil, assets: 11, now: .now) && need(""))
    #expect(!need("2026-12-21T01:00:00+00:00"))
    #expect(need("2026-12-20T23:00:00+00:00"))
    #expect(!need("2026-12-21T01:00:00+00:00", ["GLD": "bad"]))
    #expect(need("2026-12-21T01:00:00+00:00", ["GLD": offline, "SPY": offline]))
    // 00:30 in Kuala Lumpur is 16:30 UTC, before New York closes: checking then mustn't use up the morning's refresh.
    #expect(need("2026-12-21T16:30:00+00:00", at: "2026-12-22T00:30:00Z"))
}

@Test func unfinishedTestsAreRunAgain() {
    func index(_ f: String) -> Index { Index(engine: "", ran: "", fingerprint: f, broken: [:], strategies: [], assets: []) }
    let saved = Status(checked: "", problems: [:], fingerprint: "new")
    #expect(needsRun(saved, nil) && needsRun(saved, index("old")) && needsRun(saved, index("mixed")))
    #expect(!needsRun(saved, index("new")) && !needsRun(nil, index("new")))
}

@Test func damagedResultsAreRefused() throws {
    func json(dates: Int, held: Int, reason: Int) -> Data {
        let day = "\"2026-01-01\""
        func list(_ s: String, _ n: Int) -> String { "[" + Array(repeating: s, count: n).joined(separator: ",") + "]" }
        return Data("""
        {"ticker":"X","name":"X","fingerprint":"f","days":252,"dates":\(list(day, dates)),"price":\(list("1", dates)),"hold":\(list("1", dates)),"failed":{},
         "strategies":{"s":{"balance":\(list("1", dates)),"held":\(list("1", held)),"reasons":["in"],"reason":[0,\(reason)],"luck":null,
          "latest":{"decided":"2026-01-01","reason":"in","position":1},"measures":{"risk":0,"money":0,"annual":0,"drop":0,"invested":1,"trades":1}}}}
        """.utf8)
    }
    func whole(_ d: Data) throws -> Bool { try JSONDecoder().decode(AssetResults.self, from: d).whole }
    #expect(try whole(json(dates: 3, held: 3, reason: 0)))
    #expect(try !whole(json(dates: 3, held: 2, reason: 0)))
    #expect(try !whole(json(dates: 3, held: 3, reason: 1)))
    #expect(try !whole(json(dates: 0, held: 0, reason: 0)))
}

@Test func whatItSays() {
    let index = Index(engine: "1", ran: "", fingerprint: "", broken: ["typo.py": "SyntaxError: x"],
                      strategies: [StrategyInfo(id: "m", number: "003", name: "Momentum", kind: "", description: "")],
                      assets: [AssetInfo(ticker: "GLD", name: "Gold", through: "2026-12-18")])
    #expect(notices(nil, nil).isEmpty)
    let cutOff = Status(checked: "", problems: ["GLD": offline, "SPY": offline])
    #expect(notices(cutOff, nil) == ["Couldn't reach Yahoo, and there are no saved prices yet. Is the network on?"])
    #expect(notices(cutOff, index).first == "Couldn't reach Yahoo, so these are the last good prices. Is the network on?")
    #expect(notices(Status(checked: "", problems: ["GLD": "a price is missing", "USO": "gone"]), index, failed: ["m": "KeyError"]) == [
        "GLD is still at 18 Dec 2026: a price is missing", "USO is missing: gone",
        "typo.py was skipped: SyntaxError: x", "Momentum failed on this asset: KeyError"])
}

@Test func partlyIn() {
    #expect(explain("Holding.", held: 0.62) == "Holding. That's 62% invested.")
    #expect(explain("Holding.", held: 1) == "Holding." && explain("In cash.", held: 0) == "In cash.")
}

@Test func progressLines() {
    #expect(progress("SPY done (3 of 12)") == 0.25)
    #expect(progress("New prices saved.") == nil)
}

@Test func numbersAndDates() {
    #expect(percent(11.6) == "+1,160%" && percent(-0.252) == "-25%" && percent(0.001) == "0%")
    #expect(dollars(126_000) == "$126k" && dollars(9_500) == "$9.5k" && dollars(1_200_000) == "$1.2M")
    #expect(day("2026-12-08") == "8 Dec 2026")
}

@Test func chartLinesAlwaysFit() {
    for (low, high) in [(10_000.0, 265_000.0), (7_000, 24_000), (9_900, 10_100), (9_000, 9_500), (50, 900_000)] {
        let t = dollarTicks(low, high)
        #expect(t.count <= 6 && t.allSatisfy { $0 >= low && $0 <= high }, "\(low) \(high)")
    }
}
