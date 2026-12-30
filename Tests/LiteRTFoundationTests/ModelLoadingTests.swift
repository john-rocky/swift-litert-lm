import Foundation
import XCTest
@testable import LiteRTFoundation

final class ModelLoadingTests: XCTestCase {
  private let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  private var file: URL { root.appendingPathComponent("model.litertlm") }

  override func setUpWithError() throws {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: root)
  }

  private func resize(_ size: UInt64) throws {
    try Data().write(to: file)
    let handle = try FileHandle(forWritingTo: file)
    defer { try? handle.close() }
    try handle.truncate(atOffset: size)
  }

  private func failure(expected: Int64? = nil, reason: String = "native failure") -> ModelLoadError {
    let cause = NSError(domain: "runtime", code: 1, userInfo: [NSLocalizedDescriptionKey: reason])
    return ModelLoading.failure(file: file, expectedBytes: expected, underlying: cause)
  }

  func testOnlyMissingFilesReportModelFileNotFound() throws {
    XCTAssertThrowsError(try ModelLoading.checkFile(file)) {
      guard case LiteRTChatError.modelFileNotFound(let url) = $0 else { return XCTFail() }
      XCTAssertEqual(url, self.file)
    }
    try FileManager.default.createDirectory(at: file, withIntermediateDirectories: false)
    guard case .engine = failure() else { return XCTFail() }
    XCTAssertThrowsError(try ModelLoading.checkFile(file)) {
      guard case ModelLoadError.engine = $0 else { return XCTFail() }
    }
  }

  func testExactSizeAndNativeCause() throws {
    try resize(12)
    guard case .engine = failure() else { return XCTFail() }
    let cut = failure(expected: 42)
    guard case .incompleteFile(let details) = cut else { return XCTFail() }
    XCTAssertEqual(details.expectedBytes, 42)
    XCTAssertEqual(details.actualBytes, 12)
    for detail in ["model.litertlm", "12 bytes", "incomplete", "42 bytes", "native failure"] {
      XCTAssertTrue(cut.localizedDescription.contains(detail))
    }
    let local = root.appendingPathComponent(LiteRTModel.gemma4_E2B.fileName)
    try FileManager.default.moveItem(at: file, to: local)
    let cause = CocoaError(.fileReadUnknown)
    let error = ModelLoading.failure(file: local, expectedBytes: nil, underlying: cause)
    guard case .engine = error else { return XCTFail() }
    XCTAssertNil(error.details.expectedBytes)
    XCTAssertFalse(error.localizedDescription.contains("incomplete"))
  }

  func testDownloadNoteMustIdentifyThisFile() throws {
    try resize(12)
    let attrs = try FileManager.default.attributesOfItem(atPath: file.path)
    let inode = try XCTUnwrap(attrs[.systemFileNumber] as? NSNumber)
    let note = try JSONSerialization.data(withJSONObject: [
      "inode": inode, "source": ["address": "fixture", "size": 50], "done": []
    ])
    try note.write(to: file.appendingPathExtension("dl-info"))
    guard case .incompleteFile(let details) = failure() else { return XCTFail() }
    XCTAssertEqual(details.expectedBytes, 50)
    try Data(count: 10).write(to: file, options: .atomic)
    guard case .engine = failure() else { return XCTFail() }
  }

  func testMemoryAdviceNeedsAnApplicableCauseAndPlatform() throws {
    try resize(2_000_000_000)
    let oom = failure(reason: "Out of memory")
    guard case .likelyOutOfMemory = oom else { return XCTFail() }
    XCTAssertFalse(oom.localizedDescription.contains("entitlement"))
    try resize(2_100_000_000)
    for reason in ["unsupported backend", "operator not found", "unexpected EOF", "invalid format", "permission denied"] {
      let error = failure(reason: reason)
      guard case .engine = error else { return XCTFail() }
      XCTAssertTrue(error.localizedDescription.contains(reason))
      XCTAssertFalse(error.localizedDescription.contains("entitlement"))
    }
    XCTAssertFalse(failure(expected: 2_481_831_936).localizedDescription.contains("entitlement"))
    let large = failure()
    #if os(iOS)
    guard case .likelyOutOfMemory = large else { return XCTFail() }
    XCTAssertTrue(large.localizedDescription.contains("com.apple.developer.kernel.increased-memory-limit"))
    XCTAssertTrue(large.localizedDescription.contains("com.apple.developer.kernel.extended-virtual-addressing"))
    #else
    guard case .engine = large else { return XCTFail() }
    XCTAssertFalse(large.localizedDescription.contains("entitlement"))
    XCTAssertFalse(failure(reason: "Out of memory").localizedDescription.contains("entitlement"))
    #endif
  }

  private final class Events: @unchecked Sendable {
    private let lock = NSLock()
    private var stages: [ModelLoadStage] = []
    var values: [ModelLoadStage] { lock.withLock { stages } }
    func record(_ stage: ModelLoadStage) { lock.withLock { stages.append(stage) } }
  }

  func testSharedStagesAndHandoff() throws {
    let first = Events(), second = Events()
    let a = ModelObserver { first.record($0) }, b = ModelObserver { second.record($0) }
    let stages = LoadStages(.preparing)
    stages.join(a)
    stages.join(a)
    stages.join(b)
    XCTAssertThrowsError(try ModelUse.whileIdle {})
    try withExtendedLifetime(ModelUse()) {
      a.handoff()
      b.handoff()
      stages.finish()
      XCTAssertThrowsError(try ModelUse.whileIdle {})
    }
    try ModelUse.whileIdle {}
    stages.join(a)
    stages.finish()
    XCTAssertEqual(first.values, [.preparing, .ready])
    XCTAssertEqual(second.values, [.preparing, .ready])
    let next = LoadStages(.loading)
    next.join(a)
    next.finish()
    XCTAssertEqual(first.values, [.preparing, .ready, .loading, .ready])
  }

  func testInitializationReportsOneStageAndPreservesFailure() async throws {
    try resize(12)
    let events = Events()
    let cause = NSError(domain: "runtime", code: 7)
    do {
      try await ModelLoading.initialize(file: file, expectedBytes: nil, backend: .cpu(), onStage: { events.record($0) }) {
        throw cause
      }
      XCTFail()
    } catch ModelLoadError.engine(let details) {
      XCTAssertTrue(details.underlying as NSError === cause)
    }
    XCTAssertEqual(events.values, [.loading])
  }

  #if os(iOS) || os(macOS)
  func testMissingLocalChatReleasesSetup() async throws {
    do {
      _ = try await LiteRTChat(modelFileURL: file)
      XCTFail()
    } catch LiteRTChatError.modelFileNotFound(let url) {
      XCTAssertEqual(url, file)
    }
    try ModelUse.whileIdle {}
  }

  #if canImport(FoundationModels) && compiler(>=6.4)
  func testMissingLocalLanguageModel() throws {
    if #available(iOS 27.0, macOS 27.0, *) {
      XCTAssertThrowsError(try LiteRTLanguageModel(modelFileURL: file)) {
        guard case LiteRTChatError.modelFileNotFound(let url) = $0 else { return XCTFail() }
        XCTAssertEqual(url, self.file)
      }
    }
  }

  func testEngineConfigurationIncludesArtifactDigest() throws {
    if #available(iOS 27.0, macOS 27.0, *) {
      try resize(42)
      let keys = try ["a", "a", "b"].map { digit in
        try LiteRTLanguageModel(file: file, modalities: [], maxTokens: 2048, observer: ModelObserver(nil),
          expectedBytes: 42, artifactSHA256: String(repeating: digit, count: 64)).executorConfiguration
      }
      XCTAssertEqual(keys[0], keys[1])
      XCTAssertNotEqual(keys[0], keys[2])
    }
  }

  func testLazyModelReservesBeforeFirstResponse() throws {
    if #available(iOS 27.0, macOS 27.0, *) {
      try resize(42)
      let store = ModelStorage(modelsDirectory: root, cachesDirectory: root)
      let entry = try XCTUnwrap(store.models().first)
      try withExtendedLifetime(try LiteRTLanguageModel(modelFileURL: file)) {
        XCTAssertThrowsError(try store.delete(entry))
      }
      try store.delete(entry)
    }
  }
  #endif

  func testEmbeddingCloseReleasesWhileRetained() async throws {
    let engine = EmbeddingEngine(config: EmbeddingEngineConfig(modelPath: file.path))
    XCTAssertThrowsError(try ModelUse.whileIdle {})
    await engine.close()
    try withExtendedLifetime(engine) { try ModelUse.whileIdle {} }
  }

  // Compile the existing client calls without starting a download.
  private func trailingClosures() async throws {
    _ = try await LiteRTChat(.gemma4_E2B) { print($0.fraction) }
    _ = try await LiteRTChat(.gemma4_E2B) { print($0) }
    #if canImport(FoundationModels) && compiler(>=6.4)
    if #available(iOS 27.0, macOS 27.0, *) {
      _ = try await LiteRTLanguageModel(.gemma4_E2B) { print($0.fraction) }
      _ = try await LiteRTLanguageModel(.gemma4_E2B) { print($0) }
    }
    #endif
  }
  #endif

  func testDiskDeficit() throws {
    try ModelDownloader.checkSpace(required: 42, available: 42, for: file)
    XCTAssertThrowsError(try ModelDownloader.checkSpace(required: 42, available: 31, for: file)) {
      XCTAssertTrue($0.localizedDescription.contains("11 bytes"))
      XCTAssertTrue($0.localizedDescription.contains("model.litertlm"))
    }
  }

  func testProgressAlsoReportsStage() {
    let progress = expectation(description: "bytes")
    let stage = expectation(description: "fraction")
    let report = ModelLoading.progress({ value in
      XCTAssertEqual(value.completedBytes, 7)
      XCTAssertEqual(value.totalBytes, 10)
      progress.fulfill()
    }, { value in
      XCTAssertEqual(value, .downloading(0.7))
      stage.fulfill()
    })
    report?(.init(completedBytes: 7, totalBytes: 10))
    wait(for: [progress, stage], timeout: 1)
  }
}
