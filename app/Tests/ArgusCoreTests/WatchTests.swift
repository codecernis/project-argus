import Foundation
import Testing

@testable import ArgusCore

private let banks = Watchlist(id: "3f9c2a1b", name: "Banks", tickers: ["1155.KL", "U11.SI"], currency: "MYR", mix: .init(weights: [60, 40], strategy: "hold", reset: true))

private func folder(_ file: String?) throws -> Home {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("argus-watch-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    if let file { try Data(file.utf8).write(to: url.appendingPathComponent("watchlists.json")) }
    return Home(url)
}

/// The command's last argument, read back.
private func sent(_ c: WatchCommand) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(c.arguments.last!.utf8)) as! [String: Any]
}

@Test func theListsAreReadWithAndWithoutAMix() throws {
    let home = try folder(#"{"lists":[{"id":"3f9c2a1b","name":"Banks","tickers":["1155.KL","U11.SI"],"currency":"MYR","mix":{"weights":[60,40],"strategy":"hold","reset":true}},{"id":"00aa11bb","name":"Gold","tickers":["GLD","GC=F"],"currency":"USD","mix":null}]}"#)
    let all = try home.watchlists()
    #expect(all.first == banks && all.map(\.name) == ["Banks", "Gold"] && all[1].mix == nil && all[1].tickers == ["GLD", "GC=F"])
}

@Test func noFileIsNoListsAndABadOneSaysSo() throws {
    #expect(try folder(nil).watchlists().isEmpty)
    #expect(throws: (any Error).self) { try folder("{\"lists\":[{\"id\":1}]}").watchlists() }
    #expect(throws: (any Error).self) { try folder("not json").watchlists() }
}

@Test func theArgumentsForTheEngine() throws {
    let new = WatchCommand.save(id: nil, name: "Banks", tickers: ["1155.KL", "U11.SI"], currency: "MYR", mix: nil)
    #expect(new.arguments.dropLast() == ["watch", "save"])
    let got = try sent(new)
    // Both are always there, as null when there's nothing.
    #expect(got.keys.sorted() == ["currency", "id", "mix", "name", "tickers"] && got["id"] is NSNull && got["mix"] is NSNull && got["tickers"] as? [String] == ["1155.KL", "U11.SI"])
    let kept = try sent(.save(id: "3f9c2a1b", name: "Banks", tickers: banks.tickers, currency: "MYR", mix: banks.mix))
    let mix = try #require(kept["mix"] as? [String: Any])
    #expect(kept["id"] as? String == "3f9c2a1b" && mix["weights"] as? [Int] == [60, 40] && mix["strategy"] as? String == "hold" && mix["reset"] as? Bool == true)
    #expect(WatchCommand.rename(id: "3f9c2a1b", name: "My \"banks\"").arguments.dropLast() == ["watch", "rename"])
    #expect(try sent(.rename(id: "3f9c2a1b", name: "My \"banks\""))["name"] as? String == "My \"banks\"")
    #expect(WatchCommand.delete(id: "3f9c2a1b").arguments == ["watch", "delete", #"{"id":"3f9c2a1b"}"#])
    #expect(WatchCommand.check.arguments == ["watch", "check", "{}"])
}

@Test func savedUntilTheTickersOrTheCurrencyChange() {
    #expect(banks.holds(["1155.KL", "U11.SI"], in: "MYR"))
    #expect(banks.holds(["U11.SI", "1155.KL"], in: "MYR"))       // taken out and put back is the same set
    #expect(!banks.holds(["1155.KL"], in: "MYR"))
    #expect(!banks.holds(["1155.KL", "U11.SI", "SPY"], in: "MYR"))
    #expect(!banks.holds(["1155.KL", "SPY"], in: "MYR"))
    #expect(!banks.holds(["1155.KL", "U11.SI"], in: "USD"))
}

@Test func updatingCarriesTheMixOnlyForTheSameTickers() {
    // In the list's own order, which the weights go by.
    #expect(banks.updated(tickers: ["U11.SI", "1155.KL"], currency: "USD") == .save(id: "3f9c2a1b", name: "Banks", tickers: ["1155.KL", "U11.SI"], currency: "USD", mix: banks.mix))
    #expect(banks.updated(tickers: ["1155.KL", "SPY"], currency: "MYR") == .save(id: "3f9c2a1b", name: "Banks", tickers: ["1155.KL", "SPY"], currency: "MYR", mix: nil))
}

@Test func whatUpdatingWouldChangeIsSaid() {
    #expect(banks.change(to: ["U11.SI", "1155.KL"], in: "MYR") == nil)
    #expect(banks.change(to: ["1155.KL", "SPY", "MU"], in: "USD") == "Takes out U11.SI. Adds SPY and MU. Changes it to USD. Loses the mix.")
}

@Test func aListSaidAndShortened() {
    #expect(banks.spoken == "Banks. 1155.KL, U11.SI. In MYR")
    #expect(shortened("Banks", to: 20) == "Banks")
    #expect(shortened("Banks and insurers of South East Asia", to: 20) == "Banks and insurers…")
}
