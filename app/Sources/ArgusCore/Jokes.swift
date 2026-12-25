import Foundation

/// One line, and which template it came from.
public struct Joke: Sendable, Equatable { public let text: String; public let template: Int }

/// Templates with slots, written out in every combination. To add one, check that it reads well with every word
/// in its slots, and that it's true. Only the past and markets in general: nothing about the ticker being tested.
public enum Jokes {
    static let slots: [String: [String]] = [
        "year": ["1929", "1937", "1973", "1987", "2000", "2008", "2022"],                   // shares fell badly in each
        "firm": ["Lehman Brothers", "Enron", "Bear Stearns", "WorldCom", "Wirecard", "Washington Mutual", "Pets.com"],      // all listed, all gone
        "mania": ["tulips", "railway shares", "the South Sea Company", "dot-coms", "Florida swampland", "Beanie Babies", "NFTs"],
        "recovery": ["The Dow took 25 years to get over 1929", "The Nasdaq took 15 years to get over 2000", "The Nikkei took 34 years to get over 1989", "The S&P 500 took over five years to get past 2007"],
        "patience": ["No rush", "Take your time", "We can wait", "Long term, as they say"],
        "money": ["tulips", "Beanie Babies", "1923 marks", "Lehman shares"],
        "mark": ["market", "model", "myth", "whatever's left"],
        "oracle": ["yield curve", "tea leaves", "squiggles", "entrails", "ratings agency"],
        "nerve": ["optimism", "conviction", "patience", "exit plan"],
        "junk": ["subprime", "BBB", "guesswork", "hope"],
    ]

    /// Above the search bar.
    public static let greetings = written([
        "{year} called. It wants its confidence back.",
        "It isn't {year}. That's all we can say for certain.",
        "In {year}, this was also a good idea.",
        "{firm} had a ticker too.",
        "{firm} also came highly recommended.",
        "Nobody saw {firm} coming, according to {firm}.",
        "First {mania}, now this.",
        "{mania} went up too, for a while.",
        "Nobody regretted {mania} at the time.",
        "{recovery}. {patience}.",
        "Let's noodle. Responsibly.",
        "Long-Term Capital had two Nobel winners. You have a search bar.",
        "Newton understood gravity. He still lost money on the South Sea Company.",
        "“A permanently high plateau,” said an economist, days before the 1929 crash.",
        "In 2020, oil paid people to take it away. Anyway, hello.",
        "The Dow fell 22.6% on one Monday in 1987. How was yours?",
        "Pets.com had a Super Bowl ad. Argus has this.",
        "Past performance guarantees nothing. It's all we have, though.",
        "Bulls make money, bears make money. Argus makes charts.",
        "Diversification: being wrong in several places at once.",
        "It's only a loss if you open the app. Welcome back.",
        "Every chart is obvious from the right-hand side.",
    ])

    /// While a test runs.
    public static let waits = written([
        "Asking {year} how it felt",
        "Checking references from {firm}",
        "Pricing it in {money}",
        "Marking to {mark}",
        "Consulting the {oracle}",
        "Stress testing your {nerve}",
        "Repackaging {junk} as AAA",
        "Noodling, with leverage",
        "Buying high, for science",
        "Pretending not to know the ending",
        "Looking for a greater fool",
        "Waiting for the dip to dip",
        "Reading the footnotes nobody read",
        "Looking for tail risk. It's looking back",
        "Blaming the previous quarter",
        "Not calling it a bubble",
        "Asking the Fed for a hint",
    ])

    private static func written(_ templates: [String]) -> [Joke] {
        templates.enumerated().flatMap { i, template in
            slots.reduce([template]) { lines, slot in
                lines.flatMap { line in line.contains("{\(slot.key)}") ? slot.value.map { line.replacingOccurrences(of: "{\(slot.key)}", with: $0) } : [line] }
            }.map { Joke(text: $0.prefix(1).uppercased() + $0.dropFirst(), template: i) }
        }
    }
}

/// Deals jokes in a random order. None comes again until all have been told, even if the app is closed in between.
public struct Deck: Sendable {
    private let all: [Joke]
    /// Told since the last time round, oldest first.
    public private(set) var seen: [String]

    public init(_ all: [Joke], seen: [String] = []) {
        self.all = all
        self.seen = seen.filter { text in all.contains { $0.text == text } }
    }

    public mutating func next() -> String {
        if seen.count >= all.count { seen = Array(seen.suffix(1)) }
        let left = all.filter { !seen.contains($0.text) }
        let recent = seen.suffix(3).compactMap { text in all.first { $0.text == text }?.template }
        // A different kind of joke from the last three, while there is one.
        let fresh = left.filter { !recent.contains($0.template) }
        guard let joke = (fresh.isEmpty ? left : fresh).randomElement() else { return "" }
        seen.append(joke.text)
        return joke.text
    }
}
