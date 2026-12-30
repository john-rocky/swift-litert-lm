import Foundation

// Each edge has a single sender and receiver. A suspended sender owns the next item.
actor Channel<Value: Sendable> {
  private let capacity: Int
  private var queue: [Value] = []
  private var writer: (Value, CheckedContinuation<Void, Error>)?
  private var reader: CheckedContinuation<Value?, Error>?
  private var completion: Result<Void, Error>?

  init(capacity: Int) { self.capacity = capacity }

  func send(_ value: Value) async throws {
    try await withTaskCancellationHandler {
      try Task.checkCancellation()
      if let completion {
        try completion.get()
        throw CancellationError()
      }
      if let reader {
        self.reader = nil
        reader.resume(returning: value)
      } else if queue.count < capacity {
        queue.append(value)
      } else {
        try await withCheckedThrowingContinuation { writer = (value, $0) }
      }
    } onCancel: {
      Task { await self.finish(throwing: CancellationError()) }
    }
  }

  func next() async throws -> Value? {
    try await withTaskCancellationHandler {
      try Task.checkCancellation()
      if !queue.isEmpty {
        let value = queue.removeFirst()
        if let (pending, continuation) = writer {
          writer = nil
          queue.append(pending)
          continuation.resume()
        }
        return value
      }
      if let (pending, continuation) = writer {
        writer = nil
        continuation.resume()
        return pending
      }
      if let completion {
        try completion.get()
        return nil
      }
      return try await withCheckedThrowingContinuation { reader = $0 }
    } onCancel: {
      Task { await self.finish(throwing: CancellationError()) }
    }
  }

  func finish(throwing error: Error? = nil) {
    guard completion == nil else { return }
    completion = error.map { .failure($0) } ?? .success(())
    if error != nil { queue.removeAll() }
    writer?.1.resume(throwing: error ?? CancellationError())
    reader?.resume(with: error.map { .failure($0) } ?? .success(nil))
    writer = nil
    reader = nil
  }
}

/// A stream of transcript segments in recording order.
public struct TranscriptionStream: AsyncSequence, Sendable {
  /// One segment of the transcript.
  public typealias Element = TranscriptSegment
  fileprivate let work: @Sendable (Channel<Element>) async throws -> Void

  init(work: @escaping @Sendable (Channel<Element>) async throws -> Void) {
    self.work = work
  }

  /// Reads segments as the transcriber produces them.
  public final class AsyncIterator: AsyncIteratorProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var reading = false
    private let output = Channel<Element>(capacity: 0)
    private let work: @Sendable (Channel<Element>) async throws -> Void
    private var worker: Task<Void, Never>?

    fileprivate init(work: @escaping @Sendable (Channel<Element>) async throws -> Void) {
      self.work = work
    }

    private func start() -> Task<Void, Never> {
      Task { [work, output] in
        do {
          try await work(output)
          await output.finish()
        } catch {
          await output.finish(throwing: error)
        }
      }
    }

    deinit { worker?.cancel() }

    /// Return the next segment, or nil at the end of the recording.
    /// Only one read may be outstanding on this iterator.
    public func next() async throws -> Element? {
      let worker = try lock.withLock {
        guard !reading else { throw AudioError.message("Another next() is already reading this iterator.") }
        reading = true
        let task = self.worker ?? start()
        self.worker = task
        return task
      }
      defer { lock.withLock { reading = false } }
      do {
        let value = try await withTaskCancellationHandler {
          try await output.next()
        } onCancel: { [worker] in
          worker.cancel()
        }
        try Task.checkCancellation()
        return value
      } catch {
        worker.cancel()
        await worker.value
        throw error
      }
    }
  }

  /// Transcription starts on the first call to `next()`.
  public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(work: work) }

  /// The same stream, started only when the streams before it have ended.
  func waiting(for turn: Turn) -> TranscriptionStream {
    TranscriptionStream { [work] output in
      try await turn.take()
      do {
        try Task.checkCancellation()
        try await work(output)
        await turn.pass()
      } catch {
        await turn.pass()
        throw error
      }
    }
  }
}

/// Lets one stream at a time use the loaded models.
actor Turn {
  private var taken = false
  private var waiting: [(id: UUID, continuation: CheckedContinuation<Void, Error>)] = []

  func take() async throws {
    try Task.checkCancellation()
    if taken {
      let id = UUID()
      try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation { waiting.append((id, $0)) }
      } onCancel: {
        Task { await self.cancel(id) }
      }
    } else {
      taken = true
    }
  }

  private func cancel(_ id: UUID) {
    guard let index = waiting.firstIndex(where: { $0.id == id }) else { return }
    waiting.remove(at: index).continuation.resume(throwing: CancellationError())
  }

  func pass() {
    if waiting.isEmpty { taken = false } else { waiting.removeFirst().continuation.resume() }
  }
}

func transcriptionStream<Mel: Sendable, Encoded: Sendable>(
  source: @escaping @Sendable () async throws -> WindowReader,
  makeMel: @escaping @Sendable () throws -> (AudioWindow) throws -> Mel,
  makeEncoder: @escaping @Sendable () throws -> (Mel) throws -> Encoded,
  makeDecoder: @escaping @Sendable () throws -> (Encoded) throws -> TranscriptSegment
) -> TranscriptionStream {
  TranscriptionStream { output in
    let melQueue = Channel<Mel>(capacity: 2)
    let encoderQueue = Channel<Encoded>(capacity: 2)
    try await withThrowingTaskGroup(of: Void.self) { group in
      group.addTask {
        var reader = try await source()
        let mel = try makeMel()
        while let window = try reader.next() {
          try await melQueue.send(mel(window))
        }
        await melQueue.finish()
      }
      group.addTask {
        let encode = try makeEncoder()
        while let input = try await melQueue.next() {
          try await encoderQueue.send(encode(input))
        }
        await encoderQueue.finish()
      }
      group.addTask {
        let decode = try makeDecoder()
        while let input = try await encoderQueue.next() {
          try await output.send(decode(input))
        }
      }
      do {
        while try await group.next() != nil {}
      } catch {
        // Before the group cancels the other stages: their CancellationError must not reach the reader first.
        await output.finish(throwing: error)
        throw error
      }
    }
  }
}
