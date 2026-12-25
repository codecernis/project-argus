import Foundation
import Testing

@testable import ArgusCore

private func sizes(_ f: Figure?) -> [Double?] {
    switch f { case .bars(let m), .columns(let m), .dots(let m): m.map(\.size); default: [] }
}
private func words(_ f: Figure?) -> [String] {
    switch f {
    case .bars(let m), .columns(let m), .dots(let m): m.flatMap { [$0.label, $0.text] }
    case .place(_, let low, let high): ["Low", low, "High", high]
    case .parts: ["Top 3", "Everything else"]
    case .dip(_, _, let back, let high, let bottom): [high, bottom, back ? "Back level" : "Not back yet"]
    case .ahead: ["Today", "6 months"]
    case nil: []
    }
}
private func count(_ text: String) -> Int { text.split(separator: " ").count { $0.contains { $0.isLetter || $0.isNumber } } }

/// The reason for the redesign: a freshly opened ticker shows at most half the words it did in 5.3, picture labels counted.
/// The longer holding times open on years of figures and more cautions, so they only have to show clearly fewer.
@Test func halfTheWords() throws {
    for r in try [stock(), loss(), bank(), fund(), stock("CRYPTOCURRENCY", company: "null")] {
        for h in Horizon.allCases {
            let open = asked(r, h).prefix(2).flatMap(\.metrics)
            let before = open.map { count("\($0.name) \($0.value) \($0.sentence)") + ($0.help == nil ? 0 : 4) }.reduce(0, +)
            let now = open.filter { !$0.extra }.map { x in count("\(x.name) \(x.drawn ? "" : x.value) \(x.note ?? "") \(words(x.figure).joined(separator: " "))") }.reduce(0, +)
            #expect(Double(now) <= Double(before) * (h == .months ? 0.5 : 0.8), "\(r.kind) \(h): \(now) of \(before)")
        }
    }
}

@Test func everyPictureStaysInItsBox() throws {
    let odd = try stock { $0.company!.years[0].profit = -9e12; $0.company!.years[1].sales = nil; $0.company!.payout = 4.2; $0.company!.shares!.change = 6; $0.lately.volume = 40; $0.lately.close = 99; $0.lately.average50 = 0.0001 }
    for r in try [stock(), loss(), bank(), pence(), fund(), odd, stock("INDEX", company: "null")] {
        for range in 0..<4 {
            for m in asked(r, range: range).flatMap(\.metrics) {
                #expect(sizes(m.figure).compactMap(\.self).allSatisfy { $0.isFinite && abs($0) <= 1.000001 }, "\(m.name)")
                #expect(words(m.figure).allSatisfy { !$0.isEmpty && !$0.contains("nan") && !$0.contains("inf") }, "\(m.name)")
                #expect(m.figure != nil || !m.drawn, "\(m.name)")
            }
        }
    }
}

@Test func yearsRunLeftToRight() throws {
    guard case .columns(let pe) = metric(try stock(), "Its own past")?.figure else { return #expect(Bool(false)) }
    #expect(pe.map(\.label) == ["2023", "2024", "2025", "2026", "Now"] && pe.map(\.text) == ["28", "38", "34", "37", "38"] && pe.last!.apart)
}

@Test func whatIsntKnownIsAGapNotZero() throws {
    guard case .columns(let sales) = metric(try stock { $0.company!.years[2].sales = nil }, "Sales growth")?.figure else { return #expect(Bool(false)) }
    #expect(sales[1].size == nil && sales[1].text == "Not known")
    guard case .columns(let pe) = metric(try loss(), "Its own past")?.figure else { return #expect(Bool(false)) }
    #expect(pe[3].size == nil && pe[3].text == "Loss" && pe[4].text == "Loss")
}

@Test func lossesHangBelow() throws {
    let r = try loss()
    #expect(sizes(metric(r, "Profit each")?.figure).last!! < 0 && metric(r, "Profit each")?.note == "A loss")
    guard case .bars(let kept) = metric(r, "Profit margin")?.figure else { return #expect(Bool(false)) }
    #expect(kept.map(\.label) == ["Lost", "Sold"] && metric(r, "Profit margin")?.note == "It lost money")
}

/// The numbers in a picture have to reach someone who can't see it.
@Test func picturesAreReadAloud() throws {
    #expect(metric(try stock(), "Its own past")?.figure?.spoken == "2023: 28, 2024: 38, 2025: 34, 2026: 37, Now: 38.")
}

@Test func aQuietYearLooksQuiet() {
    let quiet = heights([100, 90]), wild = heights([100, 40])
    #expect(abs(quiet[0] - quiet[1] - 0.25) < 1e-9 && abs(quiet[0] + quiet[1] - 1) < 1e-9 && wild == [1, 0])
    #expect(heights([0, 0]) == [0.5, 0.5] && heights([]).isEmpty)
}

/// Half a percent apart must not look like the whole width.
@Test func aSmallGapLooksSmall() {
    let near = places([("a", 100, ""), ("b", 100.5, "")], narrowest: 10).map { $0.size! }
    #expect(abs(near[0] - near[1]) < 0.06 && abs(near[0] + near[1] - 1) < 1e-9)
}

@Test func aFallIsTheRealPrices() {
    let price = Price(dates: ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], close: [5, 10, 4, 7, 10])
    let there = Ride(drop: -0.6, top: "2020-01-02", bottom: "2020-01-03", back: "2020-01-07")
    #expect(dip(there, price, high: "h", bottom: "b") == .dip([1, 0.4, 0.7, 1], low: 1, back: true, high: "h", bottom: "b"))
    #expect(dip(Ride(drop: -0.6, top: "2020-01-02", bottom: "2020-01-03"), price, high: "h", bottom: "b") == .dip([1, 0.4, 0.7, 1], low: 1, back: false, high: "h", bottom: "b"))
    #expect(dip(Ride(drop: 0), price, high: "", bottom: "") == nil && dip(Ride(drop: -1, top: "2030-01-01", bottom: "2030-01-02"), price, high: "", bottom: "") == nil)
}

/// Cautions past reviewers asked for. They may move, but not behind the "?".
@Test func cautionsStayInSight() throws {
    #expect(metric(try stock { $0.ranges[3].ride.jump = "1994-07-01" }, "Worst ever")!.note!.contains("mistake at Yahoo"))
    #expect(metric(try stock { $0.ranges[2].ride.jump = "1994-07-01" }, "Worst drop")!.note!.contains("mistake at Yahoo"))
    #expect(metric(try stock(), "Next results")!.note!.contains("not confirmed"))
    #expect(metric(try stock(), "Next results")!.note!.contains("Prices often jump"))
    #expect(metric(try stock { $0.ranges[2].ride.drop = -0.1 }, "Worst ever")!.note!.contains("It can happen again."))
    #expect(metric(try loss(), "Cash")!.note == "It's losing money. It owes $94.0 billion.")
    #expect(metric(try stock { $0.company!.spare = -2e10 }, "Cash")!.note!.hasPrefix("It makes a profit."))
    #expect(metric(try stock(), "Debt")!.note!.hasPrefix("If all"))
    #expect(try metric(loss(), "Number of shares")!.extra == false && metric(stock(), "Number of shares")!.extra)
    let r = try stock { $0.ranges[2].ride.drop = -0.1 }
    #expect(asked(r).first { $0.id == .ride }!.short == "Fell 10% at worst in the last 5 years, 82% ever")
}

@Test func debtIsSaidWhenSpareCashIsnt() throws {
    #expect(metric(try stock { $0.company!.spare = nil }, "Debt")?.value == "$94.0 billion owed")
    #expect(metric(try stock { $0.company!.spare = 0 }, "Debt")?.value == "$94.0 billion owed")
}

@Test func howFarATestHasGot() {
    #expect(progress("Testing Breakout (1 of 5)")! == (0, 5) && progress("Testing Steady risk (5 of 5)")! == (4, 5))
    #expect(progress("Starting") == nil && progress("(6 of 5)") == nil && progress("(1 of 0)") == nil)
}

@Test func aTileReadsAnyFormat() throws {
    let h = try home(["tickers/SPY/result.json": sample(format: 2), "tickers/BAD/result.json": "{"])
    #expect(h.glance("SPY")?.close == [6, 7] || h.glance("SPY")?.close.last == 7)
    #expect(h.glance("SPY")?.through.count == 10)
    #expect(h.glance("BAD") == nil && h.glance("NONE") == nil && h.glance("../x") == nil)
}
