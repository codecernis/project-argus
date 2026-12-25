import Foundation
import Testing
@testable import ArgusCore

private func count(_ s: String) -> Int { plain(s).split(whereSeparator: \.isWhitespace).count }
private let ours = ["average_of_five", "breakout", "buy_the_dip", "momentum", "monthly_trend", "moving_average_cross", "steady_risk", "turn_of_month", "winter_only"]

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
    #expect(closes(chosen: true, panel: true, full: true) == .strategy)
    #expect(closes(chosen: false, panel: true, full: true) == .panel)
    #expect(closes(chosen: false, panel: false, full: true) == .chart)
    #expect(closes(chosen: false, panel: false, full: false) == .page)
}

/// The page and the panel fill the window, or the panel goes over the page. Neither is ever cut off.
@Test func thePanelFits() {
    for w in [851.0, 900, 1280, 1600] {
        let inside = w - Space.edge * 2
        #expect(panelBeside(inside) && pageWidth(inside, panel: true) + Space.cards + panelWidth(inside) == inside && pageWidth(inside, panel: true) >= 380)
    }
    for w in [300.0, 418, 566, 780] { let inside = w - Space.edge * 2; #expect(!panelBeside(inside) && panelWidth(inside) <= inside && pageWidth(inside, panel: true) == inside) }
    #expect(pageWidth(3000, panel: false) == Space.widest && pageWidth(3000, panel: true) == Space.widest)
}

@Test func aSettingThatChangedSaysSo() {
    let changed = ["20-day high, 10-day low", "100-day high, 50-day low"]
    #expect(settingText("breakout", changed) == "Setting now: 100-day high, 50-day low. Re-chosen each quarter.")
    #expect(settingText("mine", ["50 days", "50 days"]) == "Setting in use: 50 days.")
    #expect(settingText("buy_the_dip", ["RSI 25", "RSI 30"])!.hasPrefix("Setting now: buys below RSI 30. "))
    #expect(settingText("steady_risk", ["10% swings", "20% swings"])!.hasPrefix("Setting now: yearly swings near 20%. "))
    #expect(settingText("mine", []) == nil && settingText("mine", ["", ""]) == nil)
}
