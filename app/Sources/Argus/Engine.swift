import ArgusCore
import Foundation

/// Runs the Python engine as a child process, and keeps what it said.
final class Engine {
    enum Failure: Error { case missing(String), stopped(String) }
    private var process: Process?
    private let log: URL
    /// Set by the build script. The app only works on the Mac it was built on.
    static let command = ProcessInfo.processInfo.environment["ARGUS_ENGINE"] ?? Bundle.main.object(forInfoDictionaryKey: "ArgusEngine") as? String ?? ""

    init(log: URL) { self.log = log }

    /// Returns the exit code. Each line it prints is passed on as it comes.
    func run(_ arguments: [String], line: @escaping @MainActor (String) -> Void) async throws -> Int32 {
        guard FileManager.default.isExecutableFile(atPath: Self.command) else { throw Failure.missing(Self.command) }
        try? FileManager.default.createDirectory(at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: log.path) { FileManager.default.createFile(atPath: log.path, contents: nil) }
        let file = try FileHandle(forWritingTo: log)
        if arguments.first == "refresh" { try file.truncate(atOffset: 0) } else { try file.seekToEnd() }
        defer { try? file.close() }
        try file.write(contentsOf: Data("$ argus \(arguments.joined(separator: " "))\n".utf8))

        let p = Process(), pipe = Pipe()
        p.executableURL = URL(fileURLWithPath: Self.command)
        p.arguments = arguments
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe
        p.standardError = pipe
        let ended = AsyncStream<Int32> { c in p.terminationHandler = { c.yield($0.terminationStatus); c.finish() } }
        try p.run()
        process = p
        defer { process = nil }
        for try await text in pipe.fileHandleForReading.bytes.lines {
            try? file.write(contentsOf: Data((text + "\n").utf8))
            line(text)
        }
        for await code in ended { return code }
        return -1
    }

    func stop() { process?.terminate() }
}
