import ArgusCore
import SwiftUI

/// The names of the lines, under the chart. Clicking one shows only that strategy.
struct Key: View {
    @ObservedObject var m: Model
    let r: TickerResult

    var body: some View {
        Flow(gap: 8) {
            ForEach(ranked(r.strategies)) { s in
                let on = s.id == m.selected && !m.hidden, dim = m.hidden || (m.selected != nil && !on)
                Button { m.pick(s.id) } label: {
                    HStack(spacing: 6) {
                        Image(systemName: symbol(strategy: s.id)).font(.system(size: 11, weight: .semibold)).foregroundStyle(color(s, in: r).opacity(dim ? 0.6 : 1))
                        Text(s.name).font(.system(size: 12, weight: on ? .semibold : .regular)).foregroundStyle(dim ? Theme.subtext : Theme.text).lineLimit(1)
                    }
                    .padding(.horizontal, 12).frame(height: 28)
                    .background(on ? Theme.surface : Theme.mantle, in: .capsule)
                    .contentShape(.capsule)
                    // Not a Capsule: its outline is drawn with a tick at each side.
                    .overlay(RoundedRectangle(cornerRadius: 13.9, style: .circular).strokeBorder(on ? Theme.raised : Theme.surface))
                }.buttonStyle(PressStyle()).help(on ? "Show every strategy" : "Show only \(s.name)")
                    .accessibilityLabel(on ? "\(s.name), chosen. Show every strategy" : "Show only \(s.name)").accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }
}

/// Left to right, and on to the next row where there's no room.
private struct Flow: Layout {
    let gap: Double

    private func place(_ all: Subviews, _ width: Double) -> (at: [CGRect], size: CGSize) {
        var x = 0.0, y = 0.0, row = 0.0, wide = 0.0, at: [CGRect] = []
        for one in all {
            let ideal = one.sizeThatFits(.unspecified), size = CGSize(width: min(ideal.width, width), height: ideal.height)
            if x > 0, x + size.width > width { (x, y, row) = (0, y + row + gap, 0) }
            at.append(.init(origin: .init(x: x, y: y), size: size))
            (row, wide) = (max(row, size.height), max(wide, x + size.width))
            x += size.width + gap
        }
        return (at, .init(width: wide, height: y + row))
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize { place(subviews, proposal.width ?? .infinity).size }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (one, at) in zip(subviews, place(subviews, bounds.width).at) {
            one.place(at: .init(x: bounds.minX + at.minX, y: bounds.minY + at.minY), proposal: .init(at.size))
        }
    }
}
