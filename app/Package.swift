// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Argus",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "ArgusCore"),
        .executableTarget(name: "Argus", dependencies: ["ArgusCore"], swiftSettings: [.defaultIsolation(MainActor.self)]),
        .testTarget(name: "ArgusCoreTests", dependencies: ["ArgusCore"]),
    ]
)
