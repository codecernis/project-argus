import Foundation

private let english = Locale(identifier: "en_US")
private let signs = ["USD": "$", "MYR": "RM", "SGD": "S$", "GBP": "£", "EUR": "€", "JPY": "¥", "HKD": "HK$", "AUD": "A$", "INR": "₹", "CNY": "CN¥", "ILS": "₪"]

/// Prices in hundredths, such as pence, or the US cents grain is priced in.
private let small = ["GBp": "p", "ZAc": "c", "USX": "¢", "ILA": " agorot"]
/// The currency those are hundredths of.
let wholes = ["GBp": "GBP", "ZAc": "ZAR", "USX": "USD", "ILA": "ILS"]

private func signed(_ v: Double, _ currency: String, _ digits: String) -> String {
    if let after = small[currency] { return (v < 0 ? "−" : "") + digits + after }
    return (v < 0 ? "−" : "") + (signs[currency] ?? currency + (currency.isEmpty ? "" : " ")) + digits
}

/// Two decimals under 100, unless it's a whole number, and more for tiny ones. None from 100 up, unless `digits` asks for them, as a price does.
public func money(_ v: Double, _ currency: String, digits: Int = 0) -> String {
    let size = abs(v)
    if digits > 0, size >= 1 || digits > 2 { return signed(v, currency, size.formatted(.number.precision(.fractionLength(digits)).locale(english))) }
    if size >= 99.995 || size == size.rounded() { return signed(v, currency, size.formatted(.number.precision(.fractionLength(0)).locale(english))) }
    if size < 0.1 { return signed(v, currency, size.formatted(.number.precision(.significantDigits(1...2)).locale(english))) }
    return signed(v, currency, ((size * 100).rounded() / 100).formatted(.number.precision(.fractionLength(2)).locale(english)))
}

/// 5_020_000_000_000 becomes $5.0 trillion.
public func bigMoney(_ v: Double, _ currency: String) -> String {
    for (size, word) in [(1e12, "trillion"), (1e9, "billion"), (1e6, "million")] where abs(v) >= size * 0.9995 {
        let n = abs(v) / size
        return signed(v, currency, n.formatted(.number.precision(.fractionLength(n < 99.95 ? 1 : 0)).locale(english)) + " " + word)
    }
    return money(v.rounded(), currency)
}
