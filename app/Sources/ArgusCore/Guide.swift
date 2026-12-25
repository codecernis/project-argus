import Foundation

/// Something written about a rule, and what Argus says it found.
public struct Source: Sendable { public let title, by, says: String; public let url: URL }

/// A built-in strategy in simple words. Keywords in `rule` are marked `[shown](argus:key)`.
public struct Guide: Sendable { public let rule, works, struggles: String; public let sources: [Source] }

/// What a keyword means, and the site to read more at.
public struct Word: Sendable { public let title, meaning, from: String; public let url: URL }

private func source(_ title: String, _ by: String, _ says: String, _ url: String) -> Source { Source(title: title, by: by, says: says, url: URL(string: url)!) }
private func word(_ title: String, _ meaning: String, _ from: String, _ url: String) -> Word { Word(title: title, meaning: meaning, from: from, url: URL(string: url)!) }

private let brock = source("Simple Technical Trading Rules", "Brock, Lakonishok and LeBaron, 1992", "Tested on the Dow from 1897 to 1986, this kind of rule had strong support.", "https://ideas.repec.org/a/bla/jfinan/v47y1992i5p1731-64.html")
private let pooled = source("Out-of-Sample Equity Premium Prediction", "Rapach, Strauss and Zhou, 2010", "Combining many forecasts of the US market beat relying on single ones. Those were forecasts, not trading rules.", "https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html")
private let zakamulin = source("The real-life performance of market timing", "Zakamulin, 2014", "Reported results for these rules are highly overstated once costs and hindsight are counted.", "https://ideas.repec.org/a/pal/assmgt/v15y2014i4d10.1057_jam.2014.25.html")

/// By strategy id. One you wrote yourself has none. In each, the source in favour comes first.
public let guides: [String: Guide] = [
    "breakout": Guide(
        rule: "A [breakout](argus:breakout) here is the highest close in a set number of days. The lowest close in a shorter spell sells it.",
        works: "A long run starts. It gets in early on and stays while the run lasts.",
        struggles: "The price keeps poking out of a range and falling back. Expect many small losses between a few big wins.",
        sources: [brock, source("Data-Snooping, Technical Trading Rule Performance, and the Bootstrap", "Sullivan, Timmermann and White, 1999", "Over the next ten years, 1987 to 1996, there was scant evidence such rules were worth anything.",
            "https://bashtage.github.io/kevinsheppard.com/files/teaching/mfe/advanced-econometrics/Sullivan_Timmermann_White.pdf")]),
    "buy_the_dip": Guide(
        rule: "[RSI](argus:rsi) scores recent rises against falls, from 0 to 100. Buys at a low score, sells above 55.",
        works: "A sharp fall is a wobble in something that keeps rising.",
        struggles: "A fall keeps going. It buys on the way down and has no way to cut a loss.",
        sources: [source("Testing a Basic Mean Reversion System", "Arthur Hill, StockCharts, 2016", "One analyst's test on large US shares made money, but the average loss was bigger than the average gain.",
            "https://articles.stockcharts.com/article/articles-arthurhill-2016-07-systemtrader---testing-a-basic-mean-reversion-system---catch-the-knife-or-wait-for-the-bounce-/"),
            source("Relative Strength Index (RSI)", "Fidelity", "The gauge is J. Welles Wilder's. This explains how to read it, not whether buying on it pays.",
            "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/rsi")]),
    "momentum": Guide(
        rule: "[Momentum](argus:momentum) here means today's price is above the one a set number of days ago. If not, it sells.",
        works: "The price climbs, or falls, for months at a time.",
        struggles: "The price bounces up and down. It can flip in and out for days.",
        sources: [source("Time series momentum", "Moskowitz, Ooi and Pedersen, 2012", "Across 58 futures, returns tended to continue for up to 12 months, then partly reverse.",
            "https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250"), zakamulin]),
    "moving_average_cross": Guide(
        rule: "Each [moving average](argus:average) is the mean price over its last so many days, so one jumpy day counts for little.",
        works: "There's a long, steady trend, up or down.",
        struggles: "The price zigzags: you buy high and sell low, again and again. It also reacts late.",
        sources: [brock, zakamulin]),
    "steady_risk": Guide(
        rule: "[Volatility](argus:volatility) is how much the price swings. Above a set level, it holds less. It never borrows to hold more.",
        works: "Wild spells come with falls, which they often do.",
        struggles: "The price rises wildly, because you own little of it.",
        sources: [source("Volatility Managed Portfolios", "Moreira and Muir, 2016", "Taking less risk when prices were wild gave better returns for the risk.", "https://econpapers.repec.org/RePEc:nbr:nberwo:22208"),
            source("On the performance of volatility-managed portfolios", "Cederburg and others, 2020", "Across 103 share strategies, doing this didn't reliably beat leaving them alone.", "https://ideas.repec.org/a/eee/jfinec/v138y2020i1p95-117.html")]),
    "monthly_trend": Guide(
        rule: "Compares the price with its [moving average](argus:average) at each month's first close, then leaves it alone until the next.",
        works: "Falls are long and slow. It misses most of a bad year.",
        struggles: "A crash is over within weeks. It sells after the fall and buys back after the recovery.",
        sources: [brock, zakamulin]),
    "average_of_five": Guide(
        rule: "Each rule keeps its middle setting. The [average](argus:blend) means it's often part in, part out.",
        works: "The rules fail at different times, so one covers for another.",
        struggles: "They're all wrong together, as in a sudden crash. It also never beats its own best member.",
        sources: [pooled, zakamulin]),
    "winter_only": Guide(
        rule: "This is the [sell in May](argus:halloween) idea. The exact months are picked from three choices.",
        works: "Summers are weak. It also misses half of everything bad.",
        struggles: "Summers are good, and then you're not there. Nobody agrees why it should work.",
        sources: [source("The Halloween Indicator", "Jacobsen and Zhang, told by CFA Institute, 2012", "Winters beat summers in 81 of 108 share markets.",
            "https://rpc.cfainstitute.org/blogs/enterprising-investor/2012/the-halloween-indicator-a-stock-market-anomaly-that-is-stronger-than-ever"),
            source("Stock Market Efficiency Withstands another Challenge", "Maberly and Pierce, 2004", "In the US from 1970 to 1998, two terrible months explain it: October 1987 and August 1998.", "https://econpapers.repec.org/RePEc:ejw:journl:v:1:y:2004:i:1:p:29-46")]),
    "turn_of_month": Guide(
        rule: "A [calendar effect](argus:calendar): shares once made most of their money in about four days around each month's end.",
        works: "The old pattern still holds. Being in for so few days also keeps falls smaller.",
        struggles: "The gains come in the other three weeks. It also trades about 24 times a year, and each one costs.",
        sources: [source("Equity Returns at the Turn of the Month", "McConnell and Xu, 2008", "Strong in the US from 1926 to 2005, and seen in 31 of 35 countries.", "https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html"),
            source("The disappearing turn-of-month effect", "Han, Han and Tian, 2025", "It disappears entirely after 2001, perhaps because trading got cheap.", "https://ideas.repec.org/a/eee/finlet/v71y2025ics1544612324014909.html")]),
]

public let words: [String: Word] = [
    "blend": word("Average", "Every rule gets one vote. If two of five would hold it all and the rest none, it holds 40%.", "Wikipedia", "https://en.wikipedia.org/wiki/Ensemble_averaging_(machine_learning)"),
    "halloween": word("Sell in May", "An old saying that shares do worse from May to October. Researchers call it the Halloween effect.", "Wikipedia", "https://en.wikipedia.org/wiki/Sell_in_May"),
    "calendar": word("Calendar effect", "A pattern tied to the date, not to the company or its price.", "Wikipedia", "https://en.wikipedia.org/wiki/Calendar_effect"),
    "breakout": word("Breakout", "The price moving past a level it had been stuck under or above.", "Wikipedia", "https://en.wikipedia.org/wiki/Breakout_(technical_analysis)"),
    "rsi": word("RSI", "Relative strength index, a 0 to 100 score. Below 30 is usually called oversold: it has fallen hard lately.", "Fidelity", "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/rsi"),
    "momentum": word("Momentum", "The tendency of rising prices to keep rising, and falling ones to keep falling.", "Wikipedia", "https://en.wikipedia.org/wiki/Momentum_(finance)"),
    "average": word("Moving average", "The average of the last so many prices, worked out again each day. It smooths the line, but lags behind it.", "StockCharts",
        "https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/moving-averages-simple-and-exponential"),
    "volatility": word("Volatility", "How much a price moves around, up or down.", "Wikipedia", "https://en.wikipedia.org/wiki/Volatility_(finance)"),
    "drop": word("Worst drop", "The deepest fall from a high to the low after it. Elsewhere it's called the maximum drawdown.", "Wikipedia", "https://en.wikipedia.org/wiki/Drawdown_(economics)"),
    "test": word("Test", "Running a rule over past prices to see what it would have made. Elsewhere it's called a backtest.", "Wikipedia", "https://en.wikipedia.org/wiki/Backtesting"),
]

/// A keyword's mark. Other brackets are left alone.
private var mark: Regex<(Substring, Substring, Substring)> { /\[([^\[\]]*)\]\(argus:([a-z_]+)\)/ }

/// The keys of a text's keywords, in order.
public func wordKeys(in text: String) -> [String] { text.matches(of: mark).map { String($0.2) } }

/// The text with the keyword marks taken out.
public func plain(_ text: String) -> String { text.replacing(mark) { $0.1 } }
