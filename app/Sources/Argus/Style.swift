import AppKit
import SwiftUI

/// Asteria's movements, so the two apps feel like one hand made them. With Reduce Motion on, they're all a short fade.
/// No key press ever waits for one.
enum Motion {
    static var reduced: Bool { still || NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    /// For pictures, which would catch things halfway.
    static var still = false

    /// One page or view turning into another.
    static var glide: Animation { reduced ? fade : .spring(duration: 0.38, bounce: 0) }
    /// Things arriving.
    static var settle: Animation { reduced ? fade : .spring(duration: 0.3, bounce: 0.15) }
    /// Things following your hand.
    static var snap: Animation { reduced ? fade : .spring(duration: 0.22, bounce: 0) }
    /// Things that push others along. With Reduce Motion on, they're just there.
    static var open: Animation? { reduced ? nil : settle }
    static let fade = Animation.easeOut(duration: 0.15)
    /// A line drawing itself across the chart.
    static let trace = Animation.timingCurve(0.3, 0, 0.2, 1, duration: 0.7)

    /// Going in comes from the right, going back from the left. The old one is gone early, so their words don't cross.
    static func push(from side: CGFloat) -> AnyTransition {
        reduced ? .opacity : .asymmetric(insertion: .offset(x: side).combined(with: .opacity.animation(.easeOut(duration: 0.25).delay(0.08))),
                                         removal: .offset(x: side).combined(with: .opacity.animation(.easeOut(duration: 0.1))))
    }

    /// Fades in from a little way off, and is gone the moment it's not wanted.
    static func arrive(from edge: CGFloat = 0, scale: CGFloat = 1) -> AnyTransition {
        let move: AnyTransition = reduced ? .identity : .offset(y: edge).combined(with: .scale(scale: scale))
        return .asymmetric(insertion: .opacity.combined(with: move), removal: .identity)
    }
}

/// One of several things arriving, each a moment after the last.
struct Turn: ViewModifier {
    let place: Int
    @StateObject private var here = Box(false)
    func body(content: Content) -> some View {
        let on = here.value || Motion.still
        content.opacity(on ? 1 : 0).offset(y: on || Motion.reduced ? 0 : 18)
            .onAppear { withAnimation(Motion.reduced ? Motion.fade : .spring(duration: 0.42, bounce: 0.18).delay(0.08 + 0.07 * Double(place))) { here.value = true } }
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
            .padding(.horizontal, 14).frame(height: 28)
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
                    .padding(.horizontal, 12).frame(height: 26)
                    .matchedGeometryEffect(id: name, in: slide)
                    .contentShape(.rect)
                }.buttonStyle(.plain).accessibilityLabel(label(name)).accessibilityAddTraits(on ? .isSelected : [])
            }
        }
        // One pill behind every name, so it never covers one on its way past.
        .background { if let name = all.first(where: { $0.0 == now })?.1 { Capsule().fill(Theme.surface).matchedGeometryEffect(id: name, in: slide, isSource: false) } }
        .padding(2).background(Theme.base, in: .capsule)
        // Not a Capsule: its outline is drawn with a tick at each side.
        .overlay(RoundedRectangle(cornerRadius: 14.9, style: .circular).strokeBorder(Theme.surface))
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
