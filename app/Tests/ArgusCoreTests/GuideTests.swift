import Foundation
import Testing
@testable import ArgusCore

private func count(_ s: String) -> Int { plain(s).split(whereSeparator: \.isWhitespace).count }
private let ours = ["breakout", "buy_the_dip", "momentum", "moving_average_cross", "steady_risk"]

@Test func everyStrategyHasAGuideWithTwoSources() {
    #expect(guides.keys.sorted() == ours)
    for g in guides.values { #expect(g.sources.count == 2 && Set(g.sources.map(\.url)).count == 2) }
    #expect(guides["my_idea"] == nil)
}

@Test func theCardsStayShort() {
    for g in guides.values {
        #expect(count(g.rule) <= 22)            // with the engine's description, 31 at most, and 7 for the setting, this makes 60
        #expect(count(g.works) + count(g.struggles) <= 50)
        #expect(g.sources.map { count($0.says) }.reduce(0, +) <= 50)
    }
    for w in words.values { #expect(count(w.meaning) <= 25) }
}

@Test func everyKeywordIsExplained() {
    for g in guides.values {
        #expect(!wordKeys(in: g.rule).isEmpty)
        for k in wordKeys(in: g.rule) { #expect(words[k] != nil) }
    }
    #expect(words["drop"] != nil && words["test"] != nil)
    #expect((guides.values.flatMap(\.sources).map(\.url) + words.values.map(\.url)).allSatisfy { $0.scheme == "https" })
}

@Test func linkMarks() {
    #expect(plain("[RSI](argus:rsi) scores rises.") == "RSI scores rises.")
    #expect(wordKeys(in: "[RSI](argus:rsi) and [momentum](argus:momentum)") == ["rsi", "momentum"])
    #expect(wordKeys(in: "None here (at all).") == [])
    #expect(plain("[one] (two) [RSI](argus:rsi) (0 to 100) [x](https://a.b)") == "[one] (two) RSI (0 to 100) [x](https://a.b)")
    #expect(plain("(see [the [RSI](argus:rsi)])") == "(see [the RSI])")
}

@Test func escapeClosesOneThingAtATime() {
    #expect(closes(listing: true, full: true, chosen: true) == .list)
    #expect(closes(listing: false, full: true, chosen: true) == .chart)
    #expect(closes(listing: false, full: false, chosen: true) == .strategy)
    #expect(closes(listing: false, full: false, chosen: false) == .page)
}

@Test func theListFits() {
    #expect(listWidth(window: 1280) == 400 && listWidth(window: 566) == 400)
    #expect(listWidth(window: 400) == 400 - Space.edge * 2)
}
