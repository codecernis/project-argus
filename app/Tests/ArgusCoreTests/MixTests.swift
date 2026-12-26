import Foundation
import Testing

@testable import ArgusCore

/// The engine's example, which both sides test against.
private func example() throws -> MixReply {
    let root = (0..<4).reduce(URL(fileURLWithPath: #filePath)) { u, _ in u.deletingLastPathComponent() }
    let all = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("tests/examples/compare.json"))) as! [String: Any]
    return try JSONDecoder().decode(MixReply.self, from: JSONSerialization.data(withJSONObject: all["mix"]!))
}

/// Every way of splitting 20 steps of 5 between so many.
private func splits(_ n: Int, of total: Int = 100) -> [[Int]] {
    n == 1 ? [[total]] : stride(from: 0, through: total, by: 5).flatMap { first in splits(n - 1, of: total - first).map { [first] + $0 } }
}

@Test func theExampleAnswerIsRead() throws {
    let r = try example()
    let m = try #require(r.mix)
    #expect(r.id == 3 && r.trouble == nil && r.untested == nil)
    #expect(m.from == "2021-12-27" && m.note == nil && m.currency == "MYR" && m.converted && m.dates.count == 4)
    #expect(m.tickers.map(\.ticker) == ["NVDA", "1155.KL"] && m.tickers[0].annual == 0.356 && m.line.last == 331.4)
    #expect(m.growth == 2.314 && m.annual == 0.271 && m.drop == -0.41 && m.today == [0.6, 0.4] && m.resets == 5 && m.cost == 0.0004)
}

@Test func anAnswerWithTroubleOrSomethingToTestHasNoMix() throws {
    let read = { (s: String) in try JSONDecoder().decode(MixReply.self, from: Data(s.utf8)) }
    #expect(try read(#"{"id":-4,"trouble":"NVDA wasn't tested with Momentum."}"#).trouble != nil)
    #expect(try read(#"{"id":-4,"trouble":null,"untested":["NVDA"]}"#).untested == ["NVDA"])
}

@Test func theQuestionHasTheContractsShape() throws {
    let ask = MixAsk(id: -3, tickers: ["NVDA", "1155.KL"], currency: "MYR", range: "5Y", mix: Watchlist.Mix(weights: [60, 40], strategy: "hold", reset: true))
    let got = try JSONSerialization.jsonObject(with: JSONEncoder().encode(ask)) as! [String: Any]
    #expect(got.keys.sorted() == ["currency", "id", "mix", "range", "tickers"] && got["id"] as? Int == -3)
    let mix = try #require(got["mix"] as? [String: Any])
    #expect(mix["weights"] as? [Int] == [60, 40] && mix["strategy"] as? String == "hold" && mix["reset"] as? Bool == true)
}

@Test func itStartsEqual() {
    #expect(equally(2) == [50, 50])
    #expect(equally(3) == [35, 35, 30])
    #expect(equally(4) == [25, 25, 25, 25])
}

@Test(arguments: 2...4) func everyStepFromEverySplitAddsTo100(_ n: Int) {
    for from in splits(n) {
        for i in 0..<n {
            for to in stride(from: 0, through: 100, by: 5) {
                let got = sharing(from, moving: i, to: to)
                guard got.count == n, got[i] == to, got.reduce(0, +) == 100, got.allSatisfy({ $0 >= 0 && $0 % 5 == 0 }) else {
                    Issue.record("\(from), \(i) to \(to), gave \(got)")
                    return
                }
                // Back to where it began, with the others worked out from the same start.
                #expect(to != from[i] || got == from)
                // In proportion: within a step of an exact share, or of an even one when the others had nothing.
                let others = from.indices.filter { $0 != i }, had = others.reduce(0) { $0 + from[$1] }
                let fair = others.allSatisfy { j in abs(Double(got[j]) - Double(100 - to) * (had == 0 ? 1 / Double(others.count) : Double(from[j]) / Double(had))) < 5 }
                if !fair { Issue.record("\(from), \(i) to \(to), gave \(got)"); return }
            }
        }
    }
}

@Test func theOthersShareInProportionOrEvenly() {
    #expect(sharing([50, 30, 20], moving: 0, to: 0) == [0, 60, 40])
    #expect(sharing([100, 0, 0], moving: 0, to: 50) == [50, 25, 25])
    #expect(sharing([100, 0, 0, 0], moving: 0, to: 80) == [80, 10, 5, 5])
    #expect(sharing([60, 40], moving: 1, to: 100) == [0, 100])
}

@Test func aValueBetweenStepsOrOutsideIsPutInPlace() {
    #expect(sharing([50, 50], moving: 0, to: 63) == [65, 35])
    #expect(sharing([50, 50], moving: 0, to: 140) == [100, 0])
    #expect(sharing([50, 50], moving: 0, to: -3) == [0, 100])
    #expect(sharing([50, 50], moving: 5, to: 10) == [50, 50])
}

@Test func theWordsForAnAnswer() throws {
    let m = try #require(example().mix)
    #expect(m.figures.map(\.0) == ["Growth a year", "Worst drop"])
    #expect(m.figures.map(\.1) == ["+27%", "−41%"])
    #expect(weight(0.6) == "60%" && weight(1) == "100%")
    #expect(m.spoken([55, 45]) == "With NVDA 55%, 1155.KL 45%: +27% a year, worst drop −41%. By \(day(m.to)) your split had drifted to NVDA 60%, 1155.KL 40%.")
    var short = m
    short.annual = nil
    short.growth = 0.05
    #expect(short.figures[0] == ("Growth, under a year", "+5%"))
}

@Test func aStrategySaysHowOftenItStoodOut() throws {
    var m = try #require(example().mix)
    m.stood = nil
    #expect(m.luck == nil)
    m.stood = [true, nil, false]
    #expect(m.luck == "Its timing clearly beat random timing on 1 of these 2, over all their tested years.")
    m.stood = [nil, nil]
    #expect(m.luck == nil)
}

@Test func aSplitComesBackWithItsTickers() {
    var s = Splits()
    #expect(s.of(["A", "B"]) == nil && s.fresh(3) == Watchlist.Mix(weights: [35, 35, 30], strategy: "hold", reset: true))
    s.keep(Watchlist.Mix(weights: [70, 20, 10], strategy: "momentum", reset: false), for: ["A", "B", "C"])
    #expect(s.fresh(2) == Watchlist.Mix(weights: [50, 50], strategy: "momentum", reset: false))
    s.keep(s.fresh(2), for: ["A", "C"])
    // B was taken out and put back at the end.
    #expect(s.of(["A", "C", "B"]) == Watchlist.Mix(weights: [70, 10, 20], strategy: "momentum", reset: false))
}

@Test func threeStepsUpAndThreeDownEndWhereTheyBegan() {
    let from = [40, 30, 20, 10]
    var now = from
    for to in [45, 50, 55, 50, 45, 40] { now = sharing(from, moving: 0, to: to) }
    #expect(now == from)
}

@Test func whatsBehindTheQuestionMark() throws {
    var m = try #require(example().mix)
    let all = m.help(reset: true).joined(separator: " ")
    #expect(all.contains("in MYR") && all.contains("cash") && all.contains("earns nothing") && all.contains("next to nothing") && all.contains("5 resets") && all.contains("0.04%") && all.contains("Tax isn't counted"))
    #expect(m.help(reset: false).joined().contains("never touched"))
    m.cost = 0.0000007
    #expect(m.help(reset: true).joined().contains("took under 0.01% of"))
    m.resets = 0
    #expect(m.help(reset: true).joined().contains("No January"))
    m.converted = false
    #expect(m.help(reset: true)[0].contains("its own currency"))
}

private let list = Watchlist(id: "1", name: "Maybe", tickers: ["NVDA", "1155.KL"], currency: "MYR", mix: Watchlist.Mix(weights: [60, 40], strategy: "hold", reset: true))

@Test func savedUntilTheMixChanges() {
    #expect(list.holds(["NVDA", "1155.KL"], in: "MYR", mix: list.mix))
    // By ticker, whatever the order.
    #expect(list.holds(["1155.KL", "NVDA"], in: "MYR", mix: Watchlist.Mix(weights: [40, 60], strategy: "hold", reset: true)))
    #expect(list.holds(["NVDA", "1155.KL"], in: "MYR", mix: nil))        // never opened, so it keeps what's saved
    #expect(!list.holds(["NVDA", "1155.KL"], in: "MYR", mix: Watchlist.Mix(weights: [55, 45], strategy: "hold", reset: true)))
    #expect(!list.holds(["NVDA", "1155.KL"], in: "MYR", mix: Watchlist.Mix(weights: [60, 40], strategy: "momentum", reset: true)))
    #expect(!list.holds(["NVDA", "1155.KL"], in: "MYR", mix: Watchlist.Mix(weights: [60, 40], strategy: "hold", reset: false)))
}

@Test func savingKeepsTheMixThatWasOpened() {
    let new = Watchlist.Mix(weights: [30, 70], strategy: "hold", reset: false)
    #expect(list.updated(tickers: ["1155.KL", "NVDA"], currency: "MYR", mix: new) == .save(id: "1", name: "Maybe", tickers: ["1155.KL", "NVDA"], currency: "MYR", mix: new))
    #expect(list.updated(tickers: ["1155.KL", "NVDA"], currency: "MYR") == .save(id: "1", name: "Maybe", tickers: ["NVDA", "1155.KL"], currency: "MYR", mix: list.mix))
}

@Test func whatUpdatingWouldDoToTheMixIsSaid() {
    let new = Watchlist.Mix(weights: [30, 70], strategy: "hold", reset: true)
    #expect(list.change(to: list.tickers, in: "MYR", mix: list.mix) == nil)
    #expect(list.change(to: list.tickers, in: "MYR", mix: new) == "Changes the mix.")
    #expect(list.change(to: list.tickers, in: "MYR") == nil)
    var bare = list
    bare.mix = nil
    #expect(bare.change(to: list.tickers, in: "MYR", mix: new) == "Adds the mix.")
    #expect(list.change(to: ["NVDA", "SPY"], in: "MYR") == "Takes out 1155.KL. Adds SPY. Loses the mix.")
    #expect(list.change(to: ["NVDA", "SPY"], in: "MYR", mix: new) == "Takes out 1155.KL. Adds SPY. Changes the mix.")
}
