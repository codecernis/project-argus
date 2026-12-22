import Foundation

/// The lines a child process prints, as they come. Foundation's `bytes` isn't used
/// because it reads every pipe in turn, so one that's quiet holds up the rest.
public func printed(_ from: FileHandle) -> AsyncStream<String> {
    AsyncStream { c in
        let held = Held()
        from.readabilityHandler = { handle in
            let data = handle.availableData
            for line in held.take(data) { c.yield(line) }
            if data.isEmpty { handle.readabilityHandler = nil; c.finish() }
        }
    }
}

/// What's been read since the last whole line. Only the pipe's own handler touches it, one call at a time.
private final class Held: @unchecked Sendable {
    private var rest = Data()

    /// No more data means the end, which finishes the last line.
    func take(_ data: Data) -> [String] {
        rest.append(data)
        var parts = rest.split(separator: 10, omittingEmptySubsequences: false)
        let last = parts.popLast() ?? Data()
        rest = data.isEmpty ? Data() : Data(last)
        if data.isEmpty, !last.isEmpty { parts.append(last) }
        return parts.map { String(decoding: $0, as: UTF8.self) }
    }
}
