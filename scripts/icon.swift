// Draws the icon: one of Argus's eyes, as it ended up on the peacock's tail. Usage: swift scripts/icon.swift OUT.iconset
import AppKit

let out = CommandLine.arguments[1]
try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
func color(_ h: UInt32) -> NSColor { NSColor(srgbRed: CGFloat(h >> 16 & 255) / 255, green: CGFloat(h >> 8 & 255) / 255, blue: CGFloat(h & 255) / 255, alpha: 1) }
for points in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let px = points * scale, s = CGFloat(px)
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        color(0x181825).setFill()
        NSBezierPath(roundedRect: NSRect(x: s * 0.1, y: s * 0.1, width: s * 0.8, height: s * 0.8), xRadius: s * 0.18, yRadius: s * 0.18).fill()
        for (w, h, y, c) in [(0.52, 0.62, 0.5, 0x00A888), (0.40, 0.48, 0.48, 0xD28E05), (0.30, 0.34, 0.45, 0x338CED), (0.15, 0.17, 0.43, 0x181825)] as [(CGFloat, CGFloat, CGFloat, UInt32)] {
            color(c).setFill()
            NSBezierPath(ovalIn: NSRect(x: s * (0.5 - w / 2), y: s * (y - h / 2), width: s * w, height: s * h)).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(out)/icon_\(points)x\(points)\(scale == 2 ? "@2x" : "").png"))
    }
}
