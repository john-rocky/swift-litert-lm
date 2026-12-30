import Foundation
import LiteRTLM

/// Preparation can take a minute when the GPU has no current cache.
public enum ModelLoadStage: Sendable, Equatable {
  case downloading(Double)
  case preparing
  case loading
  case ready
}

public typealias ModelStageHandler = @Sendable (ModelLoadStage) -> Void

enum ModelLoading {
  static func progress(
    _ original: (@Sendable (ModelDownloader.Progress) -> Void)?, _ stage: ModelStageHandler?
  ) -> (@Sendable (ModelDownloader.Progress) -> Void)? {
    guard let stage else { return original }
    return { progress in
      original?(progress)
      stage(.downloading(progress.fraction))
    }
  }

  static func stage(for file: URL, backend: Backend = .gpu, storage: ModelStorage = .init()) -> ModelLoadStage {
    backend == .gpu && (try? storage.hasCurrentCache(for: file)) == false ? .preparing : .loading
  }

  static func initialize(
    file: URL, expectedBytes: Int64?, backend: Backend = .gpu, onStage: ModelStageHandler?,
    start: () async throws -> Void
  ) async throws {
    onStage?(stage(for: file, backend: backend))
    do { try await start() }
    catch { throw failure(file: file, expectedBytes: expectedBytes, underlying: error) }
  }

  private static func size(of file: URL) throws -> Int64 {
    let attrs = try FileManager.default.attributesOfItem(atPath: file.resolvingSymlinksInPath().path)
    guard attrs[.type] as? FileAttributeType == .typeRegular, let size = attrs[.size] as? NSNumber else {
      throw CocoaError(.fileReadUnknown, userInfo: [NSLocalizedDescriptionKey: "Expected a regular model file."])
    }
    return size.int64Value
  }

  static func checkFile(_ file: URL, expectedBytes: Int64? = nil) throws {
    do { _ = try size(of: file) }
    catch CocoaError.fileReadNoSuchFile, CocoaError.fileNoSuchFile, POSIXError.ENOENT {
      throw LiteRTChatError.modelFileNotFound(file)
    } catch {
      throw ModelLoadError.engine(.init(file: file, actualBytes: nil, expectedBytes: expectedBytes, underlying: error))
    }
  }

  static func failure(file: URL, expectedBytes: Int64?, underlying: Error) -> ModelLoadError {
    guard let bytes = try? size(of: file) else {
      return .engine(.init(file: file, actualBytes: nil, expectedBytes: expectedBytes, underlying: underlying))
    }
    let expected = expectedBytes ?? ModelDownloader.recordedSize(of: file)
    let details = ModelLoadError.Details(file: file, actualBytes: bytes, expectedBytes: expected, underlying: underlying)
    if let expected, bytes < expected { return .incompleteFile(details) }

    let reason = underlying.localizedDescription.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    if ["out of memory", "not enough memory", "cannot allocate memory", "insufficient memory", "bad_alloc"]
      .contains(where: reason.contains) { return .likelyOutOfMemory(details) }
    #if os(iOS)
    // Only a generic failure leaves room to infer memory pressure from size alone.
    if bytes > 2_000_000_000 && (["", "native failure", "failed to create engine.", "engine initialization failed"]
      .contains(reason) || reason.hasSuffix(": no error message available")
      // What the runtime says when it cannot map the file; the reason itself only reaches the log.
      || reason.hasSuffix("litert_lm_engine_create failed with status 2: unknown")) {
      return .likelyOutOfMemory(details)
    }
    #endif
    return .engine(details)
  }
}

public enum ModelLoadError: LocalizedError {
  public struct Details: Sendable {
    public let file: URL
    public let actualBytes: Int64?
    public let expectedBytes: Int64?
    public let underlying: Error
  }

  case incompleteFile(Details)
  case likelyOutOfMemory(Details)
  case engine(Details)

  public var details: Details {
    switch self {
    case .incompleteFile(let d), .likelyOutOfMemory(let d), .engine(let d): return d
    }
  }

  public var errorDescription: String? {
    let d = details
    let reason = d.underlying.localizedDescription
    var message = "Could not load \(d.file.lastPathComponent)"
    if let bytes = d.actualBytes {
      let amount = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
      message += " (\(amount), \(bytes) bytes)"
    }
    message += ". "
    switch self {
    case .incompleteFile:
      if let expected = d.expectedBytes { message += "The file is incomplete. Expected \(expected) bytes. Download it again. " }
    case .likelyOutOfMemory:
      message += "There may not be enough memory. "
      #if os(iOS)
      if let bytes = d.actualBytes, bytes > 2_000_000_000 {
        message += "Check the entitlements com.apple.developer.kernel.increased-memory-limit "
          + "and com.apple.developer.kernel.extended-virtual-addressing. "
      }
      #endif
    case .engine:
      if (d.actualBytes ?? Int64.max) < 1_048_576 || ["truncated", "short read", "unexpected eof", "unexpected end of file"]
        .contains(where: { reason.localizedCaseInsensitiveContains($0) }) {
        message += "Check the model file or download it again. "
      }
    }
    return message + reason
  }
}

// A lazy FM model can outlive its initializer before any executor requests an engine.
final class ModelObserver: @unchecked Sendable {
  let report: ModelStageHandler?
  private let lock = NSLock()
  private var use: ModelUse? = ModelUse()

  init(_ report: ModelStageHandler?) { self.report = report }

  func handoff() { lock.withLock { use = nil } }
}

// One instance per engine task, isolated to its owner actor.
final class LoadStages {
  private let stage: ModelLoadStage
  private var waiting: [ObjectIdentifier: ModelObserver] = [:]
  private var ready = false

  init(_ stage: ModelLoadStage) { self.stage = stage }

  func join(_ observer: ModelObserver) {
    let id = ObjectIdentifier(observer)
    guard !ready, waiting[id] == nil else { return }
    waiting[id] = observer
    observer.report?(stage)
  }

  func finish() {
    ready = true
    for observer in waiting.values { observer.report?(.ready) }
    waiting.removeAll()
  }
}
