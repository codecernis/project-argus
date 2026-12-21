import AppKit
import ArgusCore
import SwiftUI

if CommandLine.arguments.contains("--check") { exit(checkSums(Home.standard)) }

final class AppDelegate: NSObject, NSApplicationDelegate {
    let capturing = CommandLine.arguments.contains("--capture")
    lazy var model = Model(home: .standard, store: capturing ? nil : .standard)
    var window: NSWindow!

    func applicationDidFinishLaunching(_: Notification) {
        window = NSWindow(contentRect: .init(x: 0, y: 0, width: 1280, height: 860), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        window.title = "Argus"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentMinSize = .init(width: 1000, height: 760)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: Root(m: model))
        window.center()
        if capturing { window.styleMask.remove(.resizable) } else { window.setFrameAutosaveName("main") }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        if capturing { capture(self) } else { model.refreshIfNeeded() }
    }

    /// Left open overnight, it still catches up.
    func applicationDidBecomeActive(_: Notification) { if window != nil, !capturing { model.refreshIfNeeded() } }
    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }
    func applicationWillTerminate(_: Notification) { model.stopEngine() }
    @objc func refresh(_: Any?) { model.refresh() }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let main = NSMenu()
for (title, items) in [
    ("Argus", [("Refresh Now", #selector(AppDelegate.refresh), "r"), ("Hide Argus", #selector(NSApplication.hide(_:)), "h"), ("Quit Argus", #selector(NSApplication.terminate(_:)), "q")]),
    ("Edit", [("Copy", #selector(NSText.copy(_:)), "c")]),
    ("Window", [("Close", #selector(NSWindow.performClose(_:)), "w"), ("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m")]),
] {
    let item = NSMenuItem(), menu = NSMenu(title: title)
    for (name, action, key) in items { menu.addItem(withTitle: name, action: action, keyEquivalent: key) }
    item.submenu = menu
    main.addItem(item)
}
app.mainMenu = main
let delegate = AppDelegate()
app.delegate = delegate
app.run()
