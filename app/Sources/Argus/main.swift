import AppKit
import ArgusCore
import SwiftUI

/// Without this the content's ideal height would set the window's size.
func hosting(_ model: Model) -> NSView {
    let view = NSHostingView(rootView: Root(m: model))
    view.sizingOptions = []
    return view
}

/// `Argus --time TICKER,TICKER,...`: asks the real engine from cold, then three other ranges, three currencies and a mix, prints how long each answer took, and quits.
func timeComparing(_ tickers: [String]) {
    let c = Comparing(home: .standard)
    Task {
        /// Milliseconds until the answer is on the object.
        @MainActor func timed(_ what: String, _ ask: () -> Void) async {
            let from = ContinuousClock.now
            await withCheckedContinuation { done in
                c.answered = { c.answered = {}; done.resume() }
                ask()
            }
            let spent = ContinuousClock.now - from
            let ms = Int(spent.components.seconds) * 1000 + Int(spent.components.attoseconds / 1_000_000_000_000_000)
            print("\(what): \(ms) ms\((c.trouble ?? c.mixTrouble).map { ", trouble: \($0)" } ?? "")")
            for left in c.leftOut { print("  \(left)") }
        }
        c.goLive(remembering: false)
        await timed("first answer") { c.begin(tickers) }
        for range in ["1Y", "YTD", "Max"] { await timed("range \(range)") { c.show(range: range) } }
        for currency in ["USD", "SGD", "EUR"] { await timed("currency \(currency)") { c.use(currency: currency) } }
        if c.canMix {
            await timed("mix opened") { c.toggleMix() }
            for share in [80.0, 25, 60] { await timed("mix weight \(Int(share))%") { c.drag(0, to: share) } }
            await timed("mix left alone") { c.use(reset: false) }
        }
        c.quit()
        exit(0)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    let shots = CommandLine.arguments.firstIndex(of: "--shots").flatMap { CommandLine.arguments.dropFirst($0 + 1).first }
    let model = Model(home: .standard)
    var window: NSWindow!
    let timing = CommandLine.arguments.firstIndex(of: "--time").flatMap { CommandLine.arguments.dropFirst($0 + 1).first }.map { $0.split(separator: ",").map { clean(String($0)) } }

    func applicationDidFinishLaunching(_: Notification) {
        if let timing {
            guard timing.count > 1, timing.count <= Comparing.most else { print("Give two to \(Comparing.most) tickers, such as NVDA,1155.KL."); exit(2) }
            return timeComparing(timing)
        }
        window = NSWindow(contentRect: .init(x: 0, y: 0, width: 1280, height: 860), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        window.title = "Argus"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(Theme.base)
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentMinSize = .init(width: 900, height: 640)
        window.isReleasedWhenClosed = false
        if let shots {
let rest = Array(CommandLine.arguments.drop { $0 != shots }.dropFirst())
            takeShots(window, into: shots, only: rest.first, named: rest.dropFirst().first?.split(separator: ",").map(String.init) ?? [])
        } else {
            window.contentView = hosting(model)
            window.center()
            window.setFrameAutosaveName("main")
            window.makeKeyAndOrderFront(nil)
            NSApp.activate()
            model.goLive()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }
    func applicationWillTerminate(_: Notification) { model.quit() }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.setActivationPolicy(delegate.timing != nil ? .prohibited : delegate.shots == nil ? .regular : .accessory)
let menu = NSMenu()
for (title, items) in [
    ("Argus", [("Hide Argus", #selector(NSApplication.hide(_:)), "h"), ("Quit Argus", #selector(NSApplication.terminate(_:)), "q")]),
    ("Edit", [("Cut", #selector(NSText.cut(_:)), "x"), ("Copy", #selector(NSText.copy(_:)), "c"), ("Paste", #selector(NSText.paste(_:)), "v"), ("Select All", #selector(NSText.selectAll(_:)), "a")]),
    ("Window", [("Close", #selector(NSWindow.performClose(_:)), "w"), ("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m")]),
] {
    let item = NSMenuItem(), submenu = NSMenu(title: title)
    for (name, action, key) in items { submenu.addItem(withTitle: name, action: action, keyEquivalent: key) }
    item.submenu = submenu
    menu.addItem(item)
}
app.mainMenu = menu
app.delegate = delegate
app.run()
