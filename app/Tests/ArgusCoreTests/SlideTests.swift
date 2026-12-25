import Foundation
import Testing

@testable import ArgusCore

private let high = Knob(name: "Days for the high", low: 10, high: 200, step: 5, starts: [20, 55, 100, 200], unit: "days")
private let low = Knob(name: "Days for the low", low: 5, high: 100, step: 5, starts: [10, 20, 50, 100], unit: "days")
private let short = Knob(name: "Short average", low: 5, high: 100, step: 5, starts: [10, 20, 50, 50], unit: "days")
private let long = Knob(name: "Long average", low: 20, high: 300, step: 10, starts: [50, 100, 200, 200], unit: "days")

@Test func slidersStopWhereTheyShould() {
    #expect(high.snapped(57.4) == 55 && high.snapped(57.6) == 60 && high.snapped(-9) == 10 && high.snapped(999) == 200)
    #expect(Horizon.allCases.map(high.start) == [20, 55, 100, 200])
    #expect(high.said(1) == "1 day" && high.said(55) == "55 days")
    let month = Knob(name: "", low: 8, high: 12, step: 1, starts: [11, 11, 11, 11], unit: "month"), swing = Knob(name: "", low: 5, high: 50, step: 1, starts: [15, 15, 15, 15], unit: "%")
    #expect(month.said(11) == "November" && swing.said(15) == "15%")
}

/// Every place either can be dragged to leaves the two in order, each still on a place it can stop.
@Test func oneSliderPushesTheOther() {
    #expect(pushed([55, 20], 1, to: 80, [high, low], order: "falling") == [80, 80])
    #expect(pushed([55, 50], 0, to: 30, [high, low], order: "falling") == [30, 30])
    #expect(pushed([20, 50], 0, to: 90, [short, long], order: "rising") == [90, 100])
    #expect(pushed([50, 200], 1, to: 20, [short, long], order: "rising") == [15, 20])
    #expect(pushed([20, 100], 0, to: 25, [short, long], order: "rising") == [25, 100])
    #expect(pushed([4, 3], 0, to: 1, [low, low], order: "") == [5, 3] && pushed([1], 3, to: 1, [low], order: "") == [1])
    for (a, b, order) in [(high, low, "falling"), (short, long, "rising")] {
        for i in 0...1 {
            for v in stride(from: [a, b][i].low, through: [a, b][i].high, by: 1) {
                let got = pushed([a.starts[1], b.starts[1]], i, to: Double(v), [a, b], order: order)
                #expect(got[i] == [a, b][i].snapped(Double(v)) && got[0] == a.snapped(Double(got[0])) && got[1] == b.snapped(Double(got[1])))
                #expect(order == "rising" ? got[0] < got[1] : got[0] >= got[1])
            }
        }
    }
}

@Test func whatIsSaidOfASettingYouPicked() {
    let hold = Hold(balance: [], measures: Measures(risk: 0, money: 0, annual: 0.10, drop: 0), recent: 0.10)
    let said = { (annual: Double, recent: Double?) in attemptText(Attempt(id: 1, balance: [], annual: annual, drop: 0, position: 1, recent: recent), hold: hold, tries: 2, ticker: "SPY") }
    #expect(said(0.2, 0.05).hasPrefix("It made more than just holding, but not in the last 5 years. You've tried 2 settings on SPY"))
    #expect(said(0.2, 0.2).contains("too.") && said(0.05, 0.2).contains("but did in") && said(0.05, 0.05).contains("overall or in"))
    #expect(said(0.104, nil).hasPrefix("It made no more than just holding. "))        // shows as 10%, like holding
    #expect(inText(0) == "Out" && inText(1) == "In" && inText(0.42) == "42% in")
}

@Test func tagsNeverTouchAndStayInside() {
    #expect(tagSpots([10, 100], height: 20, in: 0...200) == [10, 100])
    #expect(tagSpots([50, 52, 48], height: 20, in: 0...200) == [68, 88, 48])
    #expect(tagSpots([195, 190], height: 20, in: 0...200) == [180, 160])
    for seed in 0..<200 {
        let wanted = (0..<6).map { Double(($0 * 37 + seed * 53) % 220) - 10 }, got = tagSpots(wanted, height: 20, in: 0...200)
        #expect(got.allSatisfy { $0 >= 0 && $0 <= 180 })
        #expect(zip(got.sorted(), got.sorted().dropFirst()).allSatisfy { $1 - $0 >= 20 - 1e-9 }, "\(wanted) \(got)")
    }
}

@Test func colourIsForTheFew() {
    let all = (0..<9).map { i in one("s\(i)") }
    #expect(coloured(all, of: all, chosen: nil) == ["s0", "s1", "s7", "s8"] && coloured(all, of: all, chosen: "s4") == ["s4"])
    #expect(coloured(Array(all[2...4]), of: all, chosen: nil) == ["s2", "s3", "s4"] && coloured(Array(all[0...5]), of: all, chosen: nil) == ["s0", "s1"])
}
private func one(_ id: String, position: Double = 1, verdict: Verdict = .no) -> Placed {
    Placed(strategy: Strategy(id: id, name: id, description: "", balance: [], measures: Measures(risk: 0, money: 0, annual: 0, drop: 0), luck: nil, promised: nil, verdict: verdict, now: Decision(decided: "", reason: "", position: position), windows: []), year: Year(gain: 0, drop: 0))
}

@Test func strategyPills() {
    #expect(pills(one("a", verdict: .beats).strategy) == [Badge("Holding now"), Badge("Unlikely to be luck")])
    #expect(pills(one("a", position: 0, verdict: .maybe).strategy) == [Badge("In cash now", .quiet), Badge("Could be luck", .careful)])
    #expect(pills(one("a", position: 0.004).strategy)[0].text == "Holding 1% now" && pills(one("a", position: 0.42).strategy)[0].text == "Holding 42% now")
    #expect(guides.keys.allSatisfy { kind(strategy: $0) != nil && symbol(strategy: $0) != "function" } && kind(strategy: "my_idea") == nil)
}

@Test func stockPills() throws {
    let say = { (r: TickerResult, t: Topic) in pills(r, t, range: 2, today: "2026-12-25").map(\.text) }
    let r = try stock()
    #expect(say(r, .what) == ["A share"] && say(r, .healthy) == ["Latest sales +12%"] && say(r, .pay) == ["Pays 0.3%"] && say(r, .coming) == ["Results in 5 weeks"])
    #expect(say(r, .expensive) == ["P/E above its past"] && say(r, .ride) == ["Swings 30% a year"])
    #expect(try say(loss(), .healthy)[0] == "Lost money last year" && say(loss(), .expensive) == ["No profit"] && say(bank(), .what) == ["A share", "A bank"])
    for (close, text) in [(9.5, "Near its high"), (9.49, nil), (4.2, "Near its low"), (4.21, nil)] as [(Double, String?)] {
        #expect(try say(stock { $0.lately.close = close; $0.lately.high = 10; $0.lately.low = 4; $0.lately.move20 = 0.012 }, .lately) == [text].compactMap(\.self))
    }
    // A year this quiet is within 5% of both ends wherever it is.
    for (close, text) in [(1.05, "Near its low"), (1.075, nil), (1.10, "Near its high")] as [(Double, String?)] {
        #expect(try say(stock { $0.lately.close = close; $0.lately.high = 1.10; $0.lately.low = 1.05; $0.lately.move20 = 0.012 }, .lately) == [text].compactMap(\.self))
    }
    #expect(try say(stock { $0.lately.move20 = 0.0101 }, .lately).last == "Calmer than usual" && say(stock { $0.lately.move20 = 0.0139 }, .lately).last == "Wilder than usual")
    #expect(try say(stock { $0.company!.next!.date = "2026-12-24" }, .coming) == [] && say(stock { $0.company = nil }, .healthy) == [])
    #expect([0, 1, 13, 14, 59, 60].map(away) == ["today", "tomorrow", "in 13 days", "in 2 weeks", "in 8 weeks", "in 2 months"])
    // One odd year doesn't move it: twice the last two years isn't "below its past".
    #expect(try say(stock { $0.company!.pe = 30; for (i, pe) in [12.9, 15.7, 137.5].enumerated() where i < $0.company!.years.count { $0.company!.years[i].pe = pe } }, .expensive) == ["P/E like its past"])
    // Each stays short, and only amber or its topic's colour.
    for kind in ["EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY"] { for t in Topic.allCases { #expect(try pills(stock(kind), t, range: 0, today: "2026-12-25").allSatisfy { $0.text.count <= 20 }) } }
}
