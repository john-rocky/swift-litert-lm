#if os(Linux)
import Foundation
import XCTest
@testable import LiteRTFoundation

final class ModelDownloaderTests: XCTestCase {
  private let fm = FileManager.default
  private let server = Process()
  private var root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  private var file: URL { root.appendingPathComponent("m.litertlm") }
  private var base: URL!
  private var child: Bool { ProcessInfo.processInfo.environment["KILL_DOWNLOAD"] != nil }

  override func setUpWithError() throws {
    if child {
      root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["KILL_DOWNLOAD"]!)
      base = URL(string: ProcessInfo.processInfo.environment["DOWNLOAD_SERVER"]!)
      return
    }
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    let script = URL(fileURLWithPath: #filePath).resolvingSymlinksInPath()
      .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("download_server.py")
    let output = Pipe()
    server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
    server.arguments = [script.path, root.path]
    server.standardOutput = output
    try server.run()
    let port = String(decoding: output.fileHandleForReading.availableData, as: UTF8.self)
      .trimmingCharacters(in: .whitespacesAndNewlines)
    let number = try XCTUnwrap(Int(port))
    base = try XCTUnwrap(URL(string: "http://127.0.0.1:\(number)"))
  }

  private func stop() {
    if server.isRunning {
      kill(server.processIdentifier, SIGKILL)
      server.waitUntilExit()
    }
  }

  override func tearDownWithError() throws {
    guard !child else { return }
    stop()
    try fm.removeItem(at: root)
  }

  private func requests() throws -> [String] {
    try String(contentsOf: root.appendingPathComponent("log"), encoding: .utf8)
      .split(separator: "\n").map(String.init)
  }

  private func gets() throws -> [String] { try requests().filter { $0.hasPrefix("GET ") } }

  private func fetch(_ mode: String, _ size: Int64? = nil, via loader: ModelDownloader = .init()) async throws {
    try await loader.download(from: base.appendingPathComponent(mode), to: file, expectedBytes: size)
  }

  private func reject(_ mode: String, via loader: ModelDownloader = .init(), message: String = "") async {
    do {
      try await fetch(mode, via: loader)
      XCTFail("Accepted \(mode)")
    } catch {
      if !message.isEmpty { XCTAssertTrue(error.localizedDescription.contains(message), "\(error)") }
    }
    XCTAssertFalse(fm.fileExists(atPath: file.path))
  }

  func testRejectsHeadersBeforeBody() async throws {
    for mode in ["ignore", "range"] {
      let start = Date()
      await reject(mode, message: "wrong bytes")
      XCTAssertLessThan(Date().timeIntervalSince(start), 5)
    }
    XCTAssertLessThanOrEqual(try gets().count, 4)
  }

  func testVersionAndLength() async throws {
    for mode in ["change", "missing", "smallchange", "short", "long", "digest"] {
      await reject(mode)
    }
    XCTAssertEqual(try gets().filter { $0.contains("/short ") }.count, 1)
  }

  func testCutRetries() async throws {
    try await fetch("cut")
    XCTAssertEqual(try gets(), ["GET /cut -", "GET /cut bytes=64-127"])
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testRejectsWrongResumeOffset() async throws {
    await reject("badresume", message: "wrong bytes")
    XCTAssertEqual(try gets().last, "GET /badresume bytes=64-127")
  }

  func testProgressResetsRetryLimit() async throws {
    try await fetch("cuts", via: ModelDownloader(minimumBytes: 16))
    XCTAssertEqual(try gets().count, 8)
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testSteadyTransferSurvivesSeveralChecks() async throws {
    try await fetch("steady", via: ModelDownloader(stallInterval: 1, minimumBytes: 4))
    XCTAssertEqual(try gets(), ["GET /steady -"])
  }

  func testStallsResumeFromWrittenBytes() async throws {
    let loader = ModelDownloader(stallInterval: 1, minimumBytes: 16)
    try await fetch("stall", via: loader)
    XCTAssertEqual(try gets().sorted(), [
      "GET /stall bytes=0-16777215", "GET /stall bytes=16777216-16777279", "GET /stall bytes=16777232-16777279"
    ])
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 16_777_280))
    try await fetch("trickle", via: loader)
    XCTAssertEqual(try gets().last, "GET /trickle bytes=7-127")
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testNoStrongValidator() async throws {
    for mode in ["none", "weak"] {
      try await fetch(mode)
      try await fetch(mode)
      XCTAssertEqual(try file.resourceValues(forKeys: [.fileSizeKey]).fileSize, 16_777_280)
    }
    XCTAssertEqual(try requests(), ["HEAD /none -", "GET /none -", "HEAD /weak -", "GET /weak -"])
  }

  func testRedirectKeepsRangeAndCondition() async throws {
    try await fetch("redirect")
    XCTAssertEqual(try gets().filter { $0.contains("/cdn bytes=") }.count, 2)
    XCTAssertEqual(try file.resourceValues(forKeys: [.fileSizeKey]).fileSize, 16_777_280)
  }

  func testSameWrongDigestIsOnlyAValidatorAboveCostLimit() async throws {
    try await fetch("wrong")
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testConcurrentStartsAndReplacement() async throws {
    async let first: Void = fetch("slow")
    async let second: Void = fetch("slow")
    _ = try await (first, second)
    try Data().write(to: root.appendingPathComponent("replace"))
    try await fetch("slow")
    XCTAssertEqual(try requests(), ["HEAD /slow -", "GET /slow -"])
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
    try await fetch("other")
    XCTAssertEqual(try gets().count, 2)
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 98, count: 128))
    stop()
    try await fetch("other")
    do {
      try await fetch("slow")
      XCTFail("Used a different repository offline")
    } catch {}
  }

  func testNoteRequiresMatchingInodeAndSize() async throws {
    try await fetch("old")
    try Data(count: 128).write(to: file, options: .atomic)
    try await fetch("old", 128)
    try Data(count: 12).write(to: file)
    try await fetch("old")
    XCTAssertEqual(try gets().count, 3)
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testExpectedSizeAdoptsLegacyFileLocally() async throws {
    try Data(count: 128).write(to: file)
    try await fetch("old", 128)
    XCTAssertTrue(fm.fileExists(atPath: file.appendingPathExtension("dl-info").path))
    try await fetch("old")
    XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("log").path))
    XCTAssertEqual(try Data(contentsOf: file), Data(count: 128))
  }

  func testLegacyOnlineAndOffline() async throws {
    let old = Data(repeating: 42, count: 128)
    try old.write(to: file)
    try await fetch("old")
    try await fetch("old")
    XCTAssertEqual(try requests(), ["HEAD /old -"])
    XCTAssertEqual(try Data(contentsOf: file), old)
    try fm.removeItem(at: file.appendingPathExtension("dl-info"))
    try Data(count: 12).write(to: file)
    try await fetch("old")
    XCTAssertEqual(try gets().count, 1)
    try fm.removeItem(at: file.appendingPathExtension("dl-info"))
    stop()
    try await fetch("old")
    try await fetch("old", 64)
    XCTAssertFalse(fm.fileExists(atPath: file.appendingPathExtension("dl-info").path))
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
  }

  func testWholeFileRestartsAreBounded() async throws {
    let loader = ModelDownloader(minimumBytes: 16)
    let task = Task { try await self.fetch("alwayscut", via: loader) }
    let timer = Task {
      try await Task.sleep(for: .seconds(20))
      task.cancel()
    }
    defer { timer.cancel() }
    do {
      try await task.value
      XCTFail("Accepted partial body")
    } catch { XCTAssertFalse(task.isCancelled) }
    XCTAssertEqual(try gets().count, 7)
  }

  func testWaitingCancellationDoesNotNeedHandoff() async throws {
    let url = base.appendingPathComponent("park"), target = file
    let owner = Task { try await ModelDownloader.shared.download(from: url, to: target) }
    defer { owner.cancel() }
    for _ in 0..<200 where (try? gets().isEmpty) != false { try await Task.sleep(for: .milliseconds(10)) }
    XCTAssertEqual(try gets(), ["GET /park -"])
    let waiter = Task { try await ModelDownloader.shared.download(from: url, to: target) }
    try await Task.sleep(for: .milliseconds(50))
    waiter.cancel()
    let start = ContinuousClock.now
    do { try await waiter.value; XCTFail("Lost cancellation") } catch is CancellationError {}
    XCTAssertLessThan(start.duration(to: .now), .seconds(2))
    owner.cancel()
    _ = await owner.result
    try await fetch("old")
  }

  func testLiveProgressDoesNotGoBackOnRestart() async throws {
    let log = Log()
    try await ModelDownloader.shared.download(from: base.appendingPathComponent("restart"), to: file) { p in
      log.lock.withLock { log.values.append(p.completedBytes) }
    }
    let values = log.lock.withLock { log.values }
    XCTAssertEqual(try gets().count, 2)
    XCTAssertTrue(values.contains { $0 > 0 && $0 < 64 })
    XCTAssertEqual(values, values.sorted())
    XCTAssertEqual(values.last, 128)
  }

  func testPermanentFailures() async throws {
    await reject("refused", message: "403")
    await reject("full", via: ModelDownloader { _, _ in throw POSIXError(.ENOSPC) }, message: "disk space")
    XCTAssertEqual(try gets().count, 2)
  }

  func testFailedReplacementKeepsTheOldModel() async throws {
    try await fetch("old")
    let note = file.appendingPathExtension("dl-info")
    let saved = try Data(contentsOf: note)
    do {
      try await fetch("short")
      XCTFail("Accepted an incomplete replacement")
    } catch {}
    XCTAssertEqual(try Data(contentsOf: note), saved)
    XCTAssertEqual(try Data(contentsOf: file), Data(repeating: 97, count: 128))
    stop()
    try await fetch("old")
  }

  func testKillAndResume() async throws {
    if child {
      try await ModelDownloader().download(from: base.appendingPathComponent("resume"), to: file) {
        if $0.completedBytes == 16_777_216 { kill(getpid(), SIGKILL) }
      }
      return
    }
    let worker = Process()
    worker.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
    worker.arguments = ["\(String(reflecting: Self.self))/testKillAndResume"]
    var environment = ProcessInfo.processInfo.environment
    environment["KILL_DOWNLOAD"] = root.path
    environment["DOWNLOAD_SERVER"] = base.absoluteString
    worker.environment = environment
    try worker.run()
    worker.waitUntilExit()
    XCTAssertEqual(worker.terminationStatus, SIGKILL)
    XCTAssertFalse(fm.fileExists(atPath: file.path))
    let bits = file.appendingPathExtension("dl-bits")
    let record = try Data(contentsOf: bits)
    try await fetch("resume")
    XCTAssertEqual(try gets().filter { $0.contains("bytes=0-") }.count, 1)
    XCTAssertEqual(try file.resourceValues(forKeys: [.fileSizeKey]).fileSize, 16_777_280)

    try fm.moveItem(at: file, to: file.appendingPathExtension("partial"))
    try record.write(to: bits)
    let handle = try FileHandle(forWritingTo: file.appendingPathExtension("partial"))
    try handle.truncate(atOffset: 10)
    try handle.close()
    try await fetch("resume")
    XCTAssertEqual(try gets().filter { $0.contains("bytes=0-") }.count, 2)
    XCTAssertEqual(try file.resourceValues(forKeys: [.fileSizeKey]).fileSize, 16_777_280)
  }
}
private final class Log: @unchecked Sendable {
  let lock = NSLock()
  var values: [Int64] = []
}

final class DownloadStateTests: XCTestCase {
  private let fm = FileManager.default
  private let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  private var file: URL { root.appendingPathComponent("m.litertlm") }
  private let base = URL(string: "http://127.0.0.1:1")!

  override func setUpWithError() throws {
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws { try fm.removeItem(at: root) }

  func testFileOfAnOlderVersionOpensWithoutANetwork() async throws {
    try Data(count: 128).write(to: file)
    try await ModelDownloader().download(from: base.appendingPathComponent("m"), to: file)
    XCTAssertEqual(try Data(contentsOf: file), Data(count: 128))
    XCTAssertFalse(fm.fileExists(atPath: file.appendingPathExtension("dl-info").path))
  }

  func testAllocatedSpaceExcludesHoles() throws {
    try Data(count: 65536).write(to: file)
    let handle = try FileHandle(forWritingTo: file)
    try handle.truncate(atOffset: 1048576)
    try handle.close()
    let needed = ModelDownloader.additionalSpace(for: file, size: 1048576, remaining: 1048576)
    XCTAssertGreaterThan(needed, 0)
    XCTAssertLessThanOrEqual(needed, 1048576 - 65536)
  }

  func testRetryCreditRequiresAnAdvancedOffset() {
    XCTAssertEqual(ModelDownloader.reusableBytes(received: 12, length: 16, strong: false), 0)
    XCTAssertEqual(ModelDownloader.reusableBytes(received: 16, length: 16, strong: true), 0)
    XCTAssertEqual(ModelDownloader.reusableBytes(received: 12, length: 16, strong: true), 12)
  }

  func testRangesCountOnlyNewBytes() {
    let log = Log()
    let chunk: Int64 = 16_777_216
    let meter = ModelDownloader.Meter(size: chunk + 64, completed: 0) { progress in
      log.lock.withLock { log.values.append(progress.completedBytes) }
    }
    meter.update(0, through: 256)
    meter.update(1, through: chunk + 32)
    meter.update(0, through: 128)
    meter.update(1, through: chunk + 64, saved: true)
    meter.update(0, through: chunk, saved: true)
    let values = log.lock.withLock { log.values }
    XCTAssertEqual(values.prefix(2), [0, 256])
    XCTAssertEqual(values.suffix(2), [320, chunk + 64])
    XCTAssertEqual(values, values.sorted())
  }

  func testCaseAliasesWaitForEachOther() async throws {
    let loader = ModelDownloader()
    let log = Log()
    let entered = expectation(description: "owner entered")
    let owner = Task {
      try await loader.exclusive("Models/Test.litertlm") {
        entered.fulfill()
        try await Task.sleep(for: .milliseconds(100))
        log.lock.withLock { log.values.append(1) }
      }
    }
    await fulfillment(of: [entered], timeout: 2)
    try await loader.exclusive("models/TEST.litertlm") {
      log.lock.withLock { log.values.append(2) }
    }
    try await owner.value
    XCTAssertEqual(log.values, [1, 2])
  }

  func testWaiterDoesNotNeedOwnerToFinish() async throws {
    let loader = ModelDownloader()
    let started = expectation(description: "owner admitted")
    let owner = Task {
      try await loader.exclusive("path") {
        started.fulfill()
        try await Task.sleep(for: .seconds(5))
      }
    }
    defer { owner.cancel() }
    await fulfillment(of: [started], timeout: 2)
    let waiter = Task { try await loader.exclusive("path") { XCTFail("Cancelled waiter ran") } }
    try await Task.sleep(for: .milliseconds(50))
    let start = ContinuousClock.now
    waiter.cancel()
    do { try await waiter.value; XCTFail("Lost cancellation") } catch is CancellationError {}
    XCTAssertLessThan(start.duration(to: .now), .seconds(2))
    owner.cancel()
    _ = await owner.result
    try await loader.exclusive("path") {}
  }
}
#endif
