import ArgusCore
import SwiftUI

/// Soft colours that say what something is about. None is green or red, which are kept for the year's best and worst.
enum Tint {
    static let sky = Theme.hex(0x89DCEB), teal = Theme.hex(0x94E2D5), lavender = Theme.hex(0xB4BEFE), peach = Theme.hex(0xFAB387)
    static let blue = Theme.hex(0x89B4FA), pink = Theme.hex(0xF5C2E7), mauve = Theme.hex(0xCBA6F7)

    static func of(_ t: Topic) -> Color {
        switch t { case .lately: sky; case .what: teal; case .healthy: lavender; case .expensive: peach; case .ride: blue; case .pay: pink; case .coming: mauve }
    }
    static func of(_ k: Kind) -> Color {
        switch k { case .trend: sky; case .dip: peach; case .calendar: mauve; case .steady: blue; case .blend: pink }
    }
}

/// A pill's words on its colour.
struct Chip: View {
    let pill: Badge, tint: Color
    init(_ pill: Badge, _ tint: Color) { (self.pill, self.tint) = (pill, tint) }

    var body: some View {
        let color = switch pill.tone { case .lit: tint; case .careful: Theme.yellow; case .quiet: Theme.subtext }
        HStack(spacing: 4) {
            if pill.tone == .careful { Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 9)).accessibilityLabel("Careful:") }
            Text(pill.text).font(.system(size: 11, weight: .semibold)).lineLimit(1).fixedSize()
        }
        .foregroundStyle(color).padding(.horizontal, 9).frame(height: 21).background(color.opacity(0.14), in: .capsule)
        .accessibilityElement(children: .combine)
    }
}

/// Chips side by side, on as many lines as they need.
struct Chips: Layout {
    private let gap = 6.0
    private func place(_ all: Subviews, _ width: Double) -> (at: [CGPoint], size: CGSize) {
        var at: [CGPoint] = [], x = 0.0, y = 0.0, line = 0.0, widest = 0.0
        for one in all {
            let size = one.sizeThatFits(.unspecified)
            if x > 0, x + size.width > width { (x, y, line) = (0, y + line + gap, 0) }
            at.append(.init(x: x, y: y))
            (x, line) = (x + size.width + gap, max(line, size.height))
            widest = max(widest, x - gap)
        }
        return (at, .init(width: widest, height: y + line))
    }
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize { place(subviews, proposal.width ?? .infinity).size }
    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (one, p) in zip(subviews, place(subviews, bounds.width).at) { one.place(at: .init(x: bounds.minX + p.x, y: bounds.minY + p.y), proposal: .unspecified) }
    }
}
