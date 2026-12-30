import Foundation
import LiteRTLM
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(UIKit)
import UIKit
#endif

/// Downloads a model, resuming ranges only when the server identifies the exact bytes.
public actor ModelDownloader {
  public struct Progress: Sendable {
    public let completedBytes: Int64
    public let totalBytes: Int64
    public var fraction: Double { totalBytes > 0 ? min(Double(completedBytes) / Double(totalBytes), 1) : 0 }
  }

  public static let shared = ModelDownloader()
  private static let chunkSize: Int64 = 16 * 1024 * 1024
  private static let maxConnections = 8
  private typealias Waiter = (id: UUID, continuation: CheckedContinuation<Void, Error>)
  private var waiters: [String: [Waiter]] = [:]

  typealias Writer = @Sendable (FileHandle, Data) throws -> Void
  private typealias Options = (interval: TimeInterval, minimum: Int64, write: Writer)
  private let options: Options
  public init() { self.init(write: nil) }
  init(stallInterval: TimeInterval = 20, minimumBytes: Int64 = 128 * 1024, write: Writer? = nil) {
    options = (stallInterval, minimumBytes, write ?? { try $0.write(contentsOf: $1) })
  }

  func exclusive(_ destination: String, _ body: @Sendable () async throws -> Void) async throws {
    let path = destination.folding(options: .caseInsensitive, locale: nil)
    try Task.checkCancellation()
    if waiters[path] == nil {
      waiters[path] = []
    } else {
      let id = UUID()
      try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation { waiters[path]!.append((id, $0)) }
      } onCancel: {
        Task { await self.cancelWaiter(id, path) }
      }
    }
    defer {
      if waiters[path]!.isEmpty { waiters[path] = nil }
      else { waiters[path]!.removeFirst().continuation.resume() }
    }
    try Task.checkCancellation()
    try await body()
  }

  private func cancelWaiter(_ id: UUID, _ path: String) {
    guard let index = waiters[path]?.firstIndex(where: { $0.id == id }) else { return }
    waiters[path]!.remove(at: index).continuation.resume(throwing: CancellationError())
  }

  /// A completed model is reused without checking for replacements at the same URL.
  /// Use ModelStorage.delete or a different revision to fetch a replacement.
  public func download(
    from url: URL, to destination: URL, expectedBytes: Int64? = nil,
    onProgress: (@Sendable (Progress) -> Void)? = nil
  ) async throws {
    let use = ModelUse()
    defer { withExtendedLifetime(use) {} }
    let path = destination.standardizedFileURL.resolvingSymlinksInPath().path
    do {
      try await Self.shared.exclusive(path) { [options] in
        #if canImport(UIKit)
        let assertion = await BackgroundAssertion()
        defer { Task { @MainActor in assertion.end() } }
        #endif
        try await Self.transfer(url, destination, expectedBytes, options, onProgress)
      }
    } catch {
      let ns = error as NSError
      if (ns.domain == NSCocoaErrorDomain && ns.code == CocoaError.fileWriteOutOfSpace.rawValue)
        || (ns.domain == NSPOSIXErrorDomain && ns.code == ENOSPC) {
        throw Self.err("There is not enough disk space. Free some space and try the download again.")
      }
      throw error
    }
  }

  private struct Source: Codable, Equatable, Sendable {
    let address: String
    let size: Int64
    let etag: String?

    var ranged: Bool { strong && size > chunkSize }
    var count: Int { ranged ? Int((size - 1) / chunkSize + 1) : 1 }

    var strong: Bool {
      guard let etag, etag.first == "\"", etag.last == "\"", etag.count >= 2 else { return false }
      return !etag.dropFirst().dropLast().contains("\"")
    }
  }

  // Bind the note to the inode so a kill between the two renames cannot mislabel the old model.
  private struct Record: Codable {
    let source: Source
    let inode: UInt64
    var done: [UInt8]

    static func read(_ url: URL) -> Record? {
      guard let size = file(url)?.size, size < 1_048_576,
        let data = try? Data(contentsOf: url) else { return nil }
      return try? JSONDecoder().decode(Self.self, from: data)
    }

    static func partial(at destination: URL) -> Record? {
      guard let record = read(destination.appendingPathExtension("dl-bits")),
        record.source.size > 0, record.done.count == record.source.count,
        let part = file(destination.appendingPathExtension("partial")),
        part.inode == record.inode, part.size <= record.source.size,
        record.done.indices.allSatisfy({ i in
          record.done[i] == 0 || (record.done[i] == 1 && min(Int64(i + 1) * chunkSize, record.source.size) <= part.size)
        }) else { return nil }
      return record
    }

    func save(_ url: URL) throws {
      try JSONEncoder().encode(self).write(to: url, options: .atomic)
      excludeFromBackup(url)
    }
  }

  private static func file(_ url: URL) -> (size: Int64, inode: UInt64)? {
    guard let a = try? FileManager.default.attributesOfItem(atPath: url.path),
      a[.type] as? FileAttributeType == .typeRegular, let size = a[.size] as? NSNumber,
      let id = a[.systemFileNumber] as? NSNumber else { return nil }
    return (size.int64Value, id.uint64Value)
  }

  // A completed note can still identify a file that has since been truncated.
  static func recordedSize(of url: URL) -> Int64? {
    guard let local = file(url), let note = Record.read(url.appendingPathExtension("dl-info")),
      note.done.isEmpty, note.inode == local.inode, note.source.size > 0 else { return nil }
    return note.source.size
  }

  static func trackedPartial(_ destination: URL) -> Bool {
    Record.partial(at: destination) != nil
  }

  private static func recorded(_ url: URL, at destination: URL) -> Bool {
    guard let saved = Record.read(destination.appendingPathExtension("dl-info")), saved.done.isEmpty,
          saved.source.address == url.absoluteString, let local = file(destination) else { return false }
    return saved.inode == local.inode && saved.source.size == local.size
  }

  private static func transfer(
    _ url: URL, _ destination: URL, _ expected: Int64?, _ options: Options,
    _ progress: (@Sendable (Progress) -> Void)?
  ) async throws {
    let fm = FileManager.default
    let note = destination.appendingPathExtension("dl-info")
    let address = url.absoluteString
    if recorded(url, at: destination) { return }

    // Versions before 0.7 left no note, but only ever placed complete files. Keep those, also without a network.
    let legacy = fm.fileExists(atPath: note.path) ? nil : file(destination)
    if let legacy, legacy.size > 0, expected == legacy.size {
      let source = Source(address: address, size: legacy.size, etag: nil)
      return try Record(source: source, inode: legacy.inode, done: []).save(note)
    }
    let probe = (legacy?.size ?? 0) > 0
    let http: HTTPURLResponse
    do { http = try await request(url, options, probe: probe) }
    catch where probe && !Task.isCancelled { return }
    guard let size = http.value(forHTTPHeaderField: "Content-Length").flatMap(Int64.init) ?? expected,
      size > 0 else { throw err("The server did not give a valid size for this file.") }
    let source = Source(address: address, size: size, etag: http.value(forHTTPHeaderField: "ETag"))
    if probe, let legacy, legacy.size == size {
      return try Record(source: source, inode: legacy.inode, done: []).save(note)
    }
    let directory = destination.deletingLastPathComponent()
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    let staging = destination.appendingPathExtension("partial")
    let bits = destination.appendingPathExtension("dl-bits")
    let ranged = source.ranged
    let volume = ModelStorage(modelsDirectory: directory)
    var state: Record
    if ranged, let old = Record.partial(at: destination), old.source == source {
      state = old
    } else {
      if fm.fileExists(atPath: bits.path) { try fm.removeItem(at: bits) }
      try Data().write(to: staging, options: .atomic)
      guard let partial = file(staging) else { throw err("Could not create the model file.") }
      state = Record(source: source, inode: partial.inode, done: Array(repeating: 0, count: source.count))
      // Cancellation can precede the first completed range.
      try state.save(bits)
      excludeFromBackup(staging)
    }

    var pending: [Segment] = []
    var remaining: Int64 = 0
    for i in state.done.indices where state.done[i] == 0 {
      let offset = Int64(i) * chunkSize
      let length = ranged ? min(chunkSize, size - offset) : size
      pending.append(Segment(source: source, index: i, offset: offset, end: offset + length))
      remaining += length
    }
    let required = additionalSpace(for: staging, size: size, remaining: remaining)
    try checkSpace(required: required, available: volume.freeSpace(), for: destination)
    let meter = Meter(size: size, completed: size - remaining, report: progress)

    // Separate sessions keep the parallel ranges off a single HTTP/2 connection.
    try await withThrowingTaskGroup(of: Segment.self) { group in
      var iterator = pending.makeIterator()
      for _ in 0..<min(maxConnections, pending.count) {
        let part = iterator.next()!
        group.addTask { try await part.fetch(url, staging, options, meter) }
      }
      while let part = try await group.next() {
        try Task.checkCancellation()
        if ranged {
          state.done[part.index] = 1
          try state.save(bits)
        }
        meter.update(part.index, through: part.end, saved: true)
        if let next = iterator.next() {
          group.addTask { try await next.fetch(url, staging, options, meter) }
        }
      }
    }

    try Task.checkCancellation()
    guard let final = file(staging), final.size == size, final.inode == state.inode else {
      throw err("The downloaded file is incomplete. Please try again.")
    }
    state.done = []
    try state.save(note)
    guard rename(staging.path, destination.path) == 0 else {
      throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    try? fm.removeItem(at: bits)
    excludeFromBackup(destination)
  }

  static func additionalSpace(for staging: URL, size: Int64, remaining: Int64) -> Int64 {
    // A later range can extend the file past sparse holes.
    var info = stat()
    guard stat(staging.path, &info) == 0 else { return remaining }
    return min(remaining, max(0, size - Int64(info.st_blocks) * 512))
  }

  static func checkSpace(required: Int64, available: Int64, for file: URL) throws {
    guard required > available else { return }
    let missing = required - available
    let amount = ByteCountFormatter.string(fromByteCount: missing, countStyle: .file)
    throw err("Not enough disk space for \(file.lastPathComponent). Free \(amount) (\(missing) bytes) more to download it.")
  }

  static func reusableBytes(received: Int64, length: Int64, strong: Bool) -> Int64 {
    strong && received < length ? received : 0
  }

  private static func request(
    _ url: URL, _ options: Options, probe: Bool = false, part: Segment? = nil,
    handle: FileHandle? = nil, meter: Meter? = nil
  ) async throws -> HTTPURLResponse {
    var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 25)
    req.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    if part == nil { req.httpMethod = "HEAD" }
    if let part, part.source.strong { req.setValue(part.source.etag, forHTTPHeaderField: "If-Match") }
    var remaining = part
    var failures = 0
    while true {
      try Task.checkCancellation()
      if let part = remaining {
        try handle?.seek(toOffset: UInt64(part.offset))
        if part.ranged { req.setValue("bytes=\(part.range)", forHTTPHeaderField: "Range") }
      }
      let stream = Stream(part: remaining, handle: handle, options: options, meter: meter)
      do { return try await stream.run(req) }
      catch let error as URLError {
        try Task.checkCancellation()
        if probe { throw error }
        if [.cannotConnectToHost, .cannotFindHost, .badURL, .unsupportedURL].contains(error.code) {
          throw err("Could not connect to the model server. Check the address and try again.")
        }
        guard [.timedOut, .networkConnectionLost, .notConnectedToInternet, .dnsLookupFailed,
          .resourceUnavailable].contains(error.code) else { throw error }
        let advance = reusableBytes(received: stream.received, length: remaining?.length ?? 0,
                                    strong: remaining?.source.strong == true)
        remaining?.offset += advance
        failures = advance > 0 ? 0 : failures + 1
        guard failures <= 6 else { throw error }
        try await Task.sleep(for: .milliseconds(failures * 500))
      }
    }
  }

  // Serialize callbacks and count each byte once, even when a whole piece restarts.
  final class Meter: @unchecked Sendable {
    private let lock = NSLock()
    private let size: Int64
    private let report: (@Sendable (Progress) -> Void)?
    private var offsets: [Int: Int64] = [:]
    private var completed: Int64
    private var nextReport = ContinuousClock.now

    init(size: Int64, completed: Int64, report: (@Sendable (Progress) -> Void)?) {
      self.size = size
      self.completed = completed
      self.report = report
      report?(Progress(completedBytes: completed, totalBytes: size))
    }

    func update(_ index: Int, through offset: Int64, saved: Bool = false) {
      guard let report else { return }
      lock.withLock {
        let previous = offsets[index] ?? Int64(index) * chunkSize
        guard offset > previous else { return }
        offsets[index] = saved ? nil : offset
        completed += offset - previous
        if saved || .now >= nextReport {
          nextReport = .now + .milliseconds(100)
          report(Progress(completedBytes: completed, totalBytes: size))
        }
      }
    }
  }

  private struct Segment: Sendable {
    let source: Source
    let index: Int
    var offset: Int64
    let end: Int64
    var length: Int64 { end - offset }
    var ranged: Bool { length != source.size }
    var range: String { "\(offset)-\(end - 1)" }

    func fetch(_ url: URL, _ staging: URL, _ options: Options, _ meter: Meter) async throws -> Self {
      let handle = try FileHandle(forWritingTo: staging)
      defer { try? handle.close() }
      _ = try await request(url, options, part: self, handle: handle, meter: meter)
      // A completion mark must never reach disk ahead of its bytes.
      try handle.synchronize()
      try handle.close()
      return self
    }

    func matches(_ http: HTTPURLResponse) -> Bool {
      if let tag = source.etag, http.value(forHTTPHeaderField: "ETag") != tag { return false }
      if let count = http.value(forHTTPHeaderField: "Content-Length"), Int64(count) != length { return false }
      let content = http.value(forHTTPHeaderField: "Content-Range")
      return ranged ? content == "bytes \(range)/\(source.size)" : content == nil
    }
  }

  // Each attempt has one serial delegate queue, including its completion callback.
  private final class Stream: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    let part: Segment?
    let handle: FileHandle?
    let options: Options
    let meter: Meter?
    var received: Int64 = 0, checked: Int64 = 0
    var failure: Error?
    var completion: CheckedContinuation<HTTPURLResponse, Error>?

    init(part: Segment?, handle: FileHandle?, options: Options, meter: Meter?) {
      self.meter = meter
      self.part = part
      self.handle = handle
      self.options = options
    }

    func run(_ request: URLRequest) async throws -> HTTPURLResponse {
      let cfg = URLSessionConfiguration.ephemeral
      cfg.urlCache = nil
      #if !canImport(FoundationNetworking)
      cfg.waitsForConnectivity = false
      #endif
      let session = URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
      defer { session.invalidateAndCancel() }
      let task = session.dataTask(with: request)
      let timer = Task {
        while part != nil {
          try await Task.sleep(for: .seconds(options.interval))
          session.delegateQueue.addOperation {
            guard self.completion != nil, self.failure == nil else { return }
            if self.received - self.checked < self.options.minimum {
              self.failure = URLError(.timedOut)
              task.cancel()
            }
            self.checked = self.received
          }
        }
      }
      defer { timer.cancel() }
      return try await withTaskCancellationHandler {
        try await withCheckedThrowingContinuation { continuation in
          session.delegateQueue.addOperation {
            guard task.state == .suspended else { return continuation.resume(throwing: CancellationError()) }
            self.completion = continuation
            task.resume()
          }
        }
      } onCancel: { task.cancel() }
    }

    func urlSession(
      _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
      newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
      var req = request
      req.httpMethod = task.originalRequest?.httpMethod
      for header in ["Range", "If-Match", "Accept-Encoding"] {
        req.setValue(task.originalRequest?.value(forHTTPHeaderField: header), forHTTPHeaderField: header)
      }
      completionHandler(req)
    }

    func urlSession(
      _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
      completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
      guard let http = response as? HTTPURLResponse else {
        failure = err("The model address did not return an HTTP response.")
        dataTask.cancel()
        completionHandler(.cancel)
        return
      }
      let code = http.statusCode
      if [408, 429, 500, 502, 503, 504].contains(code) {
        failure = URLError(.resourceUnavailable)
      } else if code >= 400 {
        failure = err("The server refused the download (HTTP \(code)). Check the address and access permissions.")
      } else if code != (part?.ranged == true ? 206 : 200) || part?.matches(http) == false
        || (http.value(forHTTPHeaderField: "Content-Encoding") ?? "identity").lowercased() != "identity" {
        failure = err("The file changed or the server sent the wrong bytes. Please restart the download.")
      }
      // FoundationNetworking can wait for the body even after a .cancel disposition.
      if failure != nil { dataTask.cancel() }
      completionHandler(failure == nil ? .allow : .cancel)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
      guard failure == nil else { return }
      guard let part, let handle, data.count <= part.length - received else {
        failure = err("The server sent more data than requested.")
        dataTask.cancel()
        return
      }
      do {
        try options.write(handle, data)
        received += Int64(data.count)
        if received < part.length { meter?.update(part.index, through: part.offset + received) }
      } catch {
        failure = error
        dataTask.cancel()
      }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
      let length = part?.length ?? 0
      if let error = failure ?? error {
        let cut = failure == nil && received > 0 && received < length && (error as? URLError)?.code == .unknown
        completion?.resume(throwing: cut ? URLError(.networkConnectionLost) : error)
      } else if let http = task.response as? HTTPURLResponse, received == length {
        completion?.resume(returning: http)
      } else {
        completion?.resume(throwing: URLError(.networkConnectionLost))
      }
      completion = nil
    }
  }

  private static func excludeFromBackup(_ url: URL) {
    var v = URLResourceValues()
    v.isExcludedFromBackup = true
    var u = url
    try? u.setResourceValues(v)
  }

  private static func err(_ msg: String) -> Error {
    NSError(domain: "LiteRTModelDownloader", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
  }
}

#if canImport(UIKit)
@MainActor private final class BackgroundAssertion {
  private var id = UIBackgroundTaskIdentifier.invalid

  // When the time is over, iOS suspends the app. The cut connections are opened again once it is back.
  init() {
    id = UIApplication.shared.beginBackgroundTask(withName: "litertlm-download") { [weak self] in self?.end() }
  }

  func end() {
    guard id != .invalid else { return }
    let handle = id
    id = .invalid
    UIApplication.shared.endBackgroundTask(handle)
  }
}
#endif
