import ArgusCore
import SwiftUI

/// Catppuccin Mocha for the surfaces, as in Asteria. The line colours pass a colour-blindness check on them, in this order.
enum Theme {
    static func hex(_ h: UInt32) -> Color { Color(red: Double(h >> 16 & 255) / 255, green: Double(h >> 8 & 255) / 255, blue: Double(h & 255) / 255) }
    static let base = hex(0x1E1E2E), mantle = hex(0x181825), surface = hex(0x313244), overlay = hex(0x6C7086)
    static let subtext = hex(0xA6ADC8), text = hex(0xCDD6F4), yellow = hex(0xF9E2AF)
    private static let lines = [0x338CED, 0xE76624, 0x00A888, 0xD28E05, 0xE24D8B, 0x9887EF, 0x0AAC23].map { hex($0) }
    private static let dashes: [[CGFloat]] = [[], [2, 4], [12, 4], [10, 3, 2, 3], [5, 3], [16, 3, 2, 3, 2, 3], [7, 7]]
    static let holdDash: [CGFloat] = [6, 4]

    /// A strategy keeps its colour and dash whether it's winning or losing.
    static func style(_ id: String, in all: [StrategyInfo]) -> (color: Color, dash: [CGFloat]) {
        guard id != "buy_and_hold" else { return (text, []) }
        let i = (all.filter { $0.id != "buy_and_hold" }.firstIndex { $0.id == id } ?? 0)
        return (lines[i % lines.count], dashes[(i + i / lines.count) % dashes.count])
    }
}

extension View {
    func card(on: Bool = false) -> some View {
        background(Theme.mantle, in: .rect(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(on ? Theme.subtext : Theme.surface, lineWidth: on ? 2 : 1))
    }
}

struct LineKey: View {
    let color: Color, dash: [CGFloat]
    var body: some View {
        Path { $0.move(to: .init(x: 0, y: 5)); $0.addLine(to: .init(x: 24, y: 5)) }
            .stroke(color, style: .init(lineWidth: 2.5, dash: dash)).frame(width: 24, height: 10).accessibilityHidden(true)
    }
}
