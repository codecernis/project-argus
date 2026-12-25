import ArgusCore
import Foundation

/// The Python engine, as child processes.
final class Engine {
    struct Missing: Error { let path: String }
    private var process: Process?
    /// Set by the build script. The app only works on the Mac it was built on.
    static let command = ProcessInfo.processInfo.environment["ARGUS_ENGINE"] ?? Bundle.main.object(forInfoDictionaryKey: "ArgusEngine") as? String ?? ""

    static func child(_ arguments: [String]) throws -> Process {
        guard FileManager.default.isExecutableFile(atPath: command) else { throw Missing(path: command) }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: command)
        p.arguments = arguments
        // Python holds its lines back when writing to a pipe unless told not to.
        p.environment = ProcessInfo.processInfo.environment.merging(["PYTHONUNBUFFERED": "1"]) { _, new in new }
        return p
    }

    /// Returns the exit code. Each line it prints is passed on as it comes.
    func run(_ arguments: [String], line: (String) -> Void) async throws -> Int32 {
        let p = try Self.child(arguments), pipe = Pipe()
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe
        p.standardError = pipe
        let ended = AsyncStream<Int32> { c in p.terminationHandler = { c.yield($0.terminationStatus); c.finish() } }
        try p.run()
        process = p
        defer { process = nil }
        for await text in printed(pipe.fileHandleForReading) where !text.trimmingCharacters(in: .whitespaces).isEmpty { line(text) }
        for await code in ended { return code }
        return -1
    }

    /// SIGTERM.
    func stop() { process?.terminate() }
}

/// An engine that stays open and answers one line with one line. It ends by itself when this app's end of the pipe closes.
final class Talker {
    private let command: String
    private var process: Process?
    private var input: FileHandle?
    init(_ command: String) { self.command = command }

    /// Starts it if it isn't running.
    func start(line: @escaping (Data) -> Void, ended: @escaping () -> Void) throws {
        guard process == nil else { return }
        signal(SIGPIPE, SIG_IGN)        // writing to an engine that has stopped listening is an error, not the end of the app
        let p = try Engine.child([command]), out = Pipe(), into = Pipe()
        p.standardInput = into
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        try p.run()
        (process, input) = (p, into.fileHandleForWriting)
        Task {
            for await text in printed(out.fileHandleForReading) { line(Data(text.utf8)) }
            (process, input) = (nil, nil)
            ended()
        }
    }

    func ask(_ question: some Encodable) {
        guard let line = try? JSONEncoder().encode(question) else { return }
        try? input?.write(contentsOf: line + Data("\n".utf8))
    }

    func stop() { process?.terminate() }
}
