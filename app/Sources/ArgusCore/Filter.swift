import Foundation

/// What was typed over the list of strategies: words to find, and sums such as `>20`, `20<` or `drop<30`.
public struct Filter: Sendable {
    enum What: String, Sendable { case gain, drop }
    enum Than: Sendable, Equatable { case number(Double), holding }
    struct Sum: Sendable, Equatable { let what: What, sign: String, than: Than }

    private enum Part: Equatable { case sign(String), than(Than), what(What), word(String) }

    let words: [String], sums: [Sum]
    /// What's missing from a half-typed sum.
    public let hint: String?
    public var isEmpty: Bool { words.isEmpty && sums.isEmpty }

    private static let names: [String: What] = ["return": .gain, "returns": .gain, "profit": .gain, "gain": .gain, "ytd": .gain, "drop": .drop, "drops": .drop]
    private static let turned = [">": "<", "<": ">", ">=": "<=", "<=": ">=", "=": "="]

    public init(_ typed: String) {
        var text = typed.lowercased()
        for (a, b) in [("≥", ">="), ("≤", "<="), ("−", "-"), ("%", " "), (",", " "), ("+", " ")] { text = text.replacing(a, with: b) }
        let parts: [Part] = text.matches(of: /[<>]=?|=|[^\s<>=]+/).compactMap { m in
            let s = String(m.0)
            if Self.turned[s] != nil { return .sign(s) }
            if s == "and" { return nil }
            if s == "holding" { return .than(.holding) }
            if let what = Self.names[s] { return .what(what) }
            return Double(s).map { .than(.number($0)) } ?? .word(s)
        }
        var words: [String] = [], sums: [Sum] = [], hint: String?, i = 0
        func at(_ k: Int) -> Part? { parts.indices.contains(k) ? parts[k] : nil }
        func sign(_ k: Int) -> String? { if case .sign(let s)? = at(k) { s } else { nil } }
        func than(_ k: Int) -> Than? { if case .than(let t)? = at(k) { t } else { nil } }
        func what(_ k: Int) -> What? { if case .what(let w)? = at(k) { w } else { nil } }
        /// `drop<-30` is read as `drop>30`, since drops are shown with a minus.
        func add(_ what: What, _ sign: String, _ than: Than) {
            if what == .drop, case .number(let n) = than, n < 0 { sums.append(Sum(what: what, sign: Self.turned[sign]!, than: .number(-n))) }
            else { sums.append(Sum(what: what, sign: sign, than: than)) }
        }
        while i < parts.count {
            if let low = than(i) {
                if let s = sign(i + 1) {                                        // 20<, 20<drop, 10<return<16
                    let named = what(i + 2)
                    add(named ?? .gain, Self.turned[s]!, low)
                    i += named == nil ? 2 : 3
                    if named != nil, let s = sign(i) {
                        if let high = than(i + 1) { add(named!, s, high); i += 2 } else { hint = "Add a number, such as >20."; i += 1 }
                    }
                } else if low == .holding { words.append("holding"); i += 1 }
                else { hint = "Add > or <, such as >20."; i += 1 }
            } else if let s = sign(i) ?? (what(i) == nil ? nil : sign(i + 1)) {     // >20, >20 returns, drop<30
                var named = what(i)
                i += named == nil ? 1 : 2
                guard let n = than(i) else { hint = "Add a number, such as >20."; continue }
                i += 1
                if named == nil, let after = what(i), sign(i + 1) == nil { named = after; i += 1 }
                add(named ?? .gain, s, n)
            } else if what(i) != nil { hint = "Add a sum, such as return>20 or drop<30."; i += 1 }
            else { if case .word(let w) = parts[i] { words.append(w) }; i += 1 }
        }
        (self.words, self.sums, self.hint) = (words, sums, hint)
    }

    /// Compares the rounded numbers on screen, so one that shows 20% is never "more than 20".
    public func finds(_ p: Placed, held: Year) -> Bool {
        let shown = { (y: Year, w: What) in w == .gain ? (y.gain * 100).rounded() : (-y.drop * 100).rounded() }
        let all = "\(p.strategy.name) \(p.strategy.description)".lowercased()
        return words.allSatisfy(all.contains) && sums.allSatisfy { sum in
            let mine = shown(p.year, sum.what), than = switch sum.than { case .number(let n): n; case .holding: shown(held, sum.what) }
            return switch sum.sign { case ">": mine > than; case "<": mine < than; case ">=": mine >= than; case "<=": mine <= than; default: mine == than }
        }
    }

    /// What it looks for, in words. Nil when that's everything.
    public var said: String? {
        let signs = [">": "more than", "<": "less than", ">=": "at least", "<=": "at most", "=": "exactly"]
        let bits = (words.isEmpty ? [] : ["“\(words.joined(separator: " "))”"]) + sums.map { sum in
            let than = switch sum.than { case .number(let n): (n < 0 ? "−" : "") + "\(abs(n).formatted(.number.locale(Locale(identifier: "en_US"))))%"; case .holding: "just holding" }
            return "\(sum.what == .gain ? "made" : "worst drop") \(signs[sum.sign]!) \(than)"
        }
        return bits.isEmpty ? nil : bits.joined(separator: ", ")
    }
}
