@testable import ArgusCore
import Testing

private let held = Year(gain: 0.10, drop: -0.20)
private func one(_ gain: Double, _ drop: Double, _ name: String = "Breakout", _ about: String = "Buys at a new high.") -> Placed {
    Placed(strategy: Strategy(id: name.lowercased(), name: name, description: about, balance: [], measures: Measures(risk: 0, money: 0, annual: 0, drop: 0), luck: nil, promised: nil, verdict: .no, now: Decision(decided: "", reason: "", position: 0), windows: []), year: Year(gain: gain, drop: drop))
}
/// Which of the gains, in whole percents, a search finds.
private func gains(_ typed: String, _ all: [Int] = [-10, 9, 10, 14, 15, 20, 21]) -> [Int] { all.filter { Filter(typed).finds(one(Double($0) / 100, -0.3), held: held) } }
private func drops(_ typed: String) -> [Int] { [10, 20, 30, 40].filter { Filter(typed).finds(one(0.12, Double(-$0) / 100), held: held) } }

@Test func sumsOnTheReturn() {
    for typed in [">14", "> 14%", "14<", "14 <", ">14 returns", "return>14", "return > 14%", "14<return", "+ >14% returns", "profit>14", "ytd >14"] { #expect(gains(typed) == [15, 20, 21], "\(typed)") }
    #expect(gains("<10") == [-10, 9] && gains("10>") == [-10, 9])
    #expect(gains(">=20") == [20, 21] && gains("≥20%") == [20, 21] && gains("<=9") == [-10, 9] && gains("=20") == [20])
    #expect(gains(">-5").first == 9 && gains("<−5") == [-10])
    #expect(gains("10<return<16") == [14, 15] && gains(">10 <16") == [14, 15] && gains(">10, <16") == [14, 15] && gains(">10 and <16") == [14, 15])
    #expect(gains(">holding") == [14, 15, 20, 21] && gains("holding<") == [14, 15, 20, 21])
}

@Test func sumsOnTheDrop() {
    #expect(drops("drop<30") == [10, 20] && drops("30>drop") == [10, 20] && drops("<30 drop") == [10, 20])
    #expect(drops("drop>-30") == [10, 20] && drops("drop<-30") == [40])        // the way drops are shown
    #expect(drops("drop<holding") == [10])
    #expect(drops(">5 drop<20") == [10] && drops(">50 drop<20") == [])
}

/// 19.6% shows as 20%, so it isn't more than 20, and 20.4% isn't either.
@Test func whatShowsIsCompared() {
    #expect(!Filter(">20").finds(one(0.204, 0), held: held) && Filter("=20").finds(one(0.196, 0), held: held))
}

@Test func wordsAndSums() {
    let p = one(0.12, -0.1, "Buy the dip", "Waits for a sharp fall.")
    for typed in ["", "  ", "dip", "Buy the DIP", "sharp", "dip >10", ">10 dip", "dip + >10%", "20> dip"] { #expect(Filter(typed).finds(p, held: held), "\(typed)") }
    for typed in ["breakout", "dip >12", "breakout >10", "zzz"] { #expect(!Filter(typed).finds(p, held: held), "\(typed)") }
}

/// Half a sum hides nothing, and says what's missing.
@Test func halfTyped() {
    for typed in [">", "20", "drop", "drop<", "return>", "10<return<", "< >", ">>", "1 2"] {
        #expect(Filter(typed).hint != nil, "\(typed)")
    }
    for typed in [">", "20", "drop", "drop<", "return>"] { #expect(Filter(typed).isEmpty, "\(typed)") }
    for typed in ["", "dip", ">20", "20<", "drop<30"] { #expect(Filter(typed).hint == nil, "\(typed)") }
    #expect(Filter("dip >").finds(one(0, 0, "Buy the dip"), held: held) && !Filter("dip >").finds(one(0, 0), held: held))
}

@Test func saidInWords() {
    #expect(Filter(">20").said == "made more than 20%" && Filter("20<").said == "made more than 20%")
    #expect(Filter("dip drop<30").said == "“dip”, worst drop less than 30%" && Filter("<-5").said == "made less than −5%")
    #expect(Filter(">=holding").said == "made at least just holding" && Filter("").said == nil && Filter(">").said == nil)
}

@Test func theYearStartsAtLastYearsClose() {
    // The first close is from before the year, and isn't in it.
    let y = Year([50, 100, 120, 90, 110], days: 3)
    #expect(abs(y.gain - 0.10) < 1e-9 && abs(y.drop + 0.25) < 1e-9)
    #expect(Year([100, 110], days: 0) == Year(gain: 0, drop: 0) && abs(Year([100, 110], days: 99).gain - 0.1) < 1e-9)
}

@Test func theBestAndTheWorst() {
    let five = [0.3, 0.2, 0.1, 0, -0.1].map { one($0, 0, "\($0)") }
    let four = bestAndWorst(five)
    #expect(four.map(\.placed.year.gain) == [0.3, 0.2, 0, -0.1] && four.map(\.good) == [true, true, false, false])
    #expect(bestAndWorst(Array(five.prefix(3))).isEmpty && bestAndWorst(Array(five.prefix(4))).count == 4)
    #expect(yearTruth(five, held: held, year: "2026") == "Just holding made +10% so far in 2026. 2 of 5 did better.")
    #expect(yearTruth(five, held: Year(gain: -0.27, drop: 0), year: "2026") == "Just holding lost 27% so far in 2026. All 5 did better.")
    #expect(yearTruth([], held: held, year: "2026") == "No strategy could be tested here.")
}
