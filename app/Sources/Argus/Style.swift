import AppKit
import SwiftUI

/// Asteria's movements, so the two apps feel like one hand made them. With Reduce Motion on, they're all a short fade.
/// No key press ever waits for one.
enum Motion {
    static var reduced: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

    /// One page or view turning into another.
    static var glide: Animation { reduced ? fade : .spring(duration: 0.38, bounce: 0) }
    /// Things arriving.
    static var settle: Animation { reduced ? fade : .spring(duration: 0.3, bounce: 0.15) }
    /// Things following your hand.
    static var snap: Animation { reduced ? fade : .spring(duration: 0.22, bounce: 0) }
    /// Things that push others along. With Reduce Motion on, they're just there.
    static var open: Animation? { reduced ? nil : settle }
    static let fade = Animation.easeOut(duration: 0.15)

    /// Fades in from a little way off, and is gone the moment it's not wanted.
    static func arrive(from edge: CGFloat = 0, scale: CGFloat = 1) -> AnyTransition {
        let move: AnyTransition = reduced ? .identity : .offset(y: edge).combined(with: .scale(scale: scale))
        return .asymmetric(insertion: .opacity.combined(with: move), removal: .identity)
    }
}

/// Gives a little under the finger.
struct PressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !Motion.reduced ? 0.96 : 1)
            .opacity(configuration.isPressed ? 0.75 : 1)
            .animation(Motion.snap, value: configuration.isPressed)
    }
}

/// Every plain button: a pill that lights up under the pointer.
struct Pill: ButtonStyle {
    @StateObject private var over = Box(false)
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .medium)).lineLimit(1).fixedSize()
            .padding(.horizontal, 12).frame(height: 26)
            .background(over.value ? Theme.raised : Theme.surface, in: .capsule).contentShape(.capsule)
            .scaleEffect(configuration.isPressed && !Motion.reduced ? 0.96 : 1)
            .opacity(configuration.isPressed ? 0.75 : 1)
            .animation(Motion.snap, value: configuration.isPressed)
            .animation(Motion.fade, value: over.value)
            .onHover { over.value = $0 }
    }
}

/// A row of pills where one is chosen, and the choice slides between them.
struct Choices<Value: Equatable>: View {
    let all: [(Value, String)], now: Value
    /// Shown before a name, if it has one.
    var symbol: (Value) -> String? = { _ in nil }
    var label: (String) -> String = { $0 }
    let pick: (Value) -> Void
    @Namespace private var slide

    var body: some View {
        HStack(spacing: 0) {
            ForEach(all, id: \.1) { value, name in
                let on = value == now
                Button { pick(value) } label: {
                    HStack(spacing: 5) {
                        if let symbol = symbol(value) { Image(systemName: symbol).font(.system(size: 11, weight: .medium)).accessibilityHidden(true) }
                        Text(name).font(.system(size: 12, weight: on ? .semibold : .regular)).lineLimit(1).fixedSize()
                    }
                    .foregroundStyle(on ? Theme.text : Theme.subtext)
                    .padding(.horizontal, 10).frame(height: 24)
                    .matchedGeometryEffect(id: name, in: slide)
                    .contentShape(.rect)
                }.buttonStyle(.plain).accessibilityLabel(label(name)).accessibilityAddTraits(on ? .isSelected : [])
            }
        }
        // One pill behind every name, so it never covers one on its way past.
        .background { if let name = all.first(where: { $0.0 == now })?.1 { Capsule().fill(Theme.surface).matchedGeometryEffect(id: name, in: slide, isSource: false) } }
        .padding(2).background(Theme.base, in: .capsule)
        // Not a Capsule: its outline is drawn with a tick at each side.
        .overlay(RoundedRectangle(cornerRadius: 13.9, style: .circular).strokeBorder(Theme.surface))
        .animation(Motion.reduced ? nil : Motion.snap, value: now)
    }
}

extension View {
    /// A panel, edged as Asteria's are.
    func card(_ radius: CGFloat = 12) -> some View {
        background(Theme.mantle, in: .rect(cornerRadius: radius)).overlay(RoundedRectangle(cornerRadius: radius).strokeBorder(Theme.surface.opacity(0.6)))
    }
    /// Titles are in New York, macOS's own serif.
    func serif(_ size: CGFloat, _ weight: Font.Weight = .medium) -> some View { font(.system(size: size, weight: weight, design: .serif)) }
}
