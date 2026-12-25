import AppKit
import ArgusCore
import SwiftUI

/// Without this the content's ideal height would set the window's size.
func hosting(_ model: Model) -> NSView {
    let view = NSHostingView(rootView: Root(m: model))
    view.sizingOptions = []
    return view
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    let shots = CommandLine.arguments.firstIndex(of: "--shots").flatMap { CommandLine.arguments.dropFirst($0 + 1).first }
    let model = Model(home: .standard)
    var window: NSWindow!

    func applicationDidFinishLaunching(_: Notification) {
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
app.setActivationPolicy(delegate.shots == nil ? .regular : .accessory)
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
