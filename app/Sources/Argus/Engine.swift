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

/// `argus serve`: stays open and answers searches. It ends by itself when this app's end of the pipe closes.
final class Finder {
    private var process: Process?
    private var input: FileHandle?

    /// Starts it if it isn't running. The first line it prints is the menus, the rest are answers.
    func start(menus: @escaping (Menus) -> Void, answer: @escaping (Answer) -> Void, ended: @escaping () -> Void) throws {
        guard process == nil else { return }
        signal(SIGPIPE, SIG_IGN)        // writing to a search that has stopped listening is an error, not the end of the app
        let p = try Engine.child(["serve"]), out = Pipe(), into = Pipe()
        p.standardInput = into
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        try p.run()
        (process, input) = (p, into.fileHandleForWriting)
        Task {
            for await line in printed(out.fileHandleForReading) {
                let data = Data(line.utf8)
                if let got = try? JSONDecoder().decode(Answer.self, from: data) { answer(got) }
                else if let got = try? JSONDecoder().decode(Menus.self, from: data), !got.exchanges.isEmpty, !got.kinds.isEmpty { menus(got) }
            }
            (process, input) = (nil, nil)
            ended()
        }
    }

    func ask(_ question: Question) {
        guard let line = try? JSONEncoder().encode(question) else { return }
        try? input?.write(contentsOf: line + Data("\n".utf8))
    }

    func stop() { process?.terminate() }
}
