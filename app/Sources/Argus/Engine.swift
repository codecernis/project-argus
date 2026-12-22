import Foundation

/// Runs the Python engine as a child process.
final class Engine {
    struct Missing: Error { let path: String }
    private var process: Process?
    /// Set by the build script. The app only works on the Mac it was built on.
    static let command = ProcessInfo.processInfo.environment["ARGUS_ENGINE"] ?? Bundle.main.object(forInfoDictionaryKey: "ArgusEngine") as? String ?? ""

    /// Returns the exit code. Each line it prints is passed on as it comes.
    func run(_ arguments: [String], line: (String) -> Void) async throws -> Int32 {
        guard FileManager.default.isExecutableFile(atPath: Self.command) else { throw Missing(path: Self.command) }
        let p = Process(), pipe = Pipe()
        p.executableURL = URL(fileURLWithPath: Self.command)
        p.arguments = arguments
        // Python holds its lines back when writing to a pipe unless told not to.
        p.environment = ProcessInfo.processInfo.environment.merging(["PYTHONUNBUFFERED": "1"]) { _, new in new }
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe
        p.standardError = pipe
        let ended = AsyncStream<Int32> { c in p.terminationHandler = { c.yield($0.terminationStatus); c.finish() } }
        try p.run()
        process = p
        defer { process = nil }
        for try await text in pipe.fileHandleForReading.bytes.lines where !text.trimmingCharacters(in: .whitespaces).isEmpty { line(text) }
        for await code in ended { return code }
        return -1
    }

    /// SIGTERM.
    func stop() { process?.terminate() }
}
