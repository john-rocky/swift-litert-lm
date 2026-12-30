import Foundation
import XCTest
@testable import LiteRTAudio
@testable import Transcribe

final class SavedTranscriptTests: XCTestCase {
  private let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  private var audio: URL { root.appendingPathComponent("clip.wav") }
  private var file: URL { audio.appendingPathExtension("transcript.json") }
  private let files = TranscriptFiles()

  override func setUpWithError() throws {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    try Data(count: 12).write(to: audio)
  }

  override func tearDownWithError() throws { try FileManager.default.removeItem(at: root) }

  private func open() async throws -> SavedTranscript {
    try await files.open(audio, revision: "pin")
  }

  private func segment(_ start: Double, _ end: Double, words: [TranscriptWord] = []) -> TranscriptSegment {
    .init(id: 0, text: "words", start: start, end: end, words: words)
  }

  func testResumeAndStaleWriters() async throws {
    var first = try await open()
    first.append(segment(0, 1))
    try await files.save(first, to: audio)
    var resumed = try await open()
    resumed.append(segment(1, 2))
    XCTAssertEqual(resumed.segments.map(\.id), [0, 1])
    try await files.save(resumed, to: audio)
    do {
      try await files.save(first, to: audio)
      XCTFail("Rolled back progress")
    } catch {}
    var complete = resumed
    complete.append(segment(2, 3))
    complete.finish(at: 3)
    try await files.save(complete, to: audio)
    do {
      try await files.save(resumed, to: audio)
      XCTFail("Rolled back done")
    } catch {}
    let reopened = try await open()
    XCTAssertTrue(reopened.done)
    XCTAssertEqual(reopened.segments.map(\.id), [0, 1, 2])
  }

  func testBadCheckpointsArePreserved() async throws {
    var saved = try await open()
    saved.append(segment(0, 1))
    let valid = try JSONEncoder().encode(saved)
    var bad = [Data("{".utf8)]
    for (field, value) in [("end", 0.5 as Any), ("end", 1e100), ("elapsed", -1)] {
      var json = try XCTUnwrap(JSONSerialization.jsonObject(with: valid) as? [String: Any])
      json[field] = value
      bad.append(try JSONSerialization.data(withJSONObject: json))
    }
    for bytes in bad {
      try bytes.write(to: file)
      let clean = try await open()
      XCTAssertTrue(clean.segments.isEmpty)
      XCTAssertFalse(clean.done)
      XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }
    let recovered = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
      .filter { $0.lastPathComponent.contains("invalid-") }.map { try Data(contentsOf: $0) }
    XCTAssertEqual(Set(recovered), Set(bad))
  }

  func testLengthInTheHeaderIsNotTrusted() async throws {
    var saved = try await open()
    saved.append(segment(0, 3.00001, words: [.init(text: "x", start: 2, end: 3.00001)]), duration: 3)
    XCTAssertEqual(saved.segments.last?.words.last?.end, 3)
    // The audio goes on past the length the header gave.
    saved.append(segment(3, 9), duration: 3)
    saved.finish(at: 3)
    try await files.save(saved, to: audio)
    let reopened = try await open()
    XCTAssertTrue(reopened.done)
    XCTAssertEqual(reopened.segments.map(\.end), [3, 9])
  }

  func testDelayedStartCanResumeAndFinish() async throws {
    var saved = try await open()
    saved.append(segment(0.25, 1))
    try await files.save(saved, to: audio)
    var resumed = try await open()
    XCTAssertEqual(resumed.segments, saved.segments)
    resumed.append(segment(1, 2))
    resumed.finish(at: 2)
    try await files.save(resumed, to: audio)
    let reopened = try await open()
    XCTAssertEqual(reopened.segments.map(\.start), [0.25, 1])
    XCTAssertTrue(reopened.done)
  }

  func testNegativeStartIsNotResumed() async throws {
    var saved = try await open()
    saved.append(segment(-0.01, 1))
    try await files.save(saved, to: audio)
    let reopened = try await open()
    XCTAssertTrue(reopened.segments.isEmpty)
  }

  func testAGapIsNotResumed() async throws {
    var saved = try await open()
    saved.append(segment(0, 1))
    saved.append(segment(2, 3))
    try await files.save(saved, to: audio)
    let reopened = try await open()
    XCTAssertTrue(reopened.segments.isEmpty)
  }

  func testFinishedTextOutlivesAModelUpdate() async throws {
    var saved = try await open()
    saved.append(segment(0, 1))
    try await files.save(saved, to: audio)
    var other = try await files.open(audio, revision: "new pin")
    XCTAssertTrue(other.segments.isEmpty)
    other.append(segment(0, 3))
    other.finish(at: 3)
    try await files.save(other, to: audio)
    let reopened = try await open()
    XCTAssertTrue(reopened.done)
  }

  @MainActor
  func testSlowFailedWritesKeepOnlyLatestAndRetryFinal() async throws {
    let writer = TranscriptWriter()
    var saved = try await open()
    var attempts: [Double] = []
    var failures = 0, done = false
    func submit() {
      writer.submit(saved) { snapshot in
        attempts.append(snapshot.end)
        if attempts.count == 1 { try await Task.sleep(for: .milliseconds(50)) }
        if attempts.count <= 2 { throw CocoaError(.fileWriteOutOfSpace) }
        try await self.files.save(snapshot, to: self.audio)
      } result: { result in
        switch result {
        case .failure: failures += 1
        case .success(let final): done = final
        }
      }
    }
    saved.append(segment(0, 1))
    submit()
    while attempts.isEmpty { await Task.yield() }
    saved.append(segment(1, 2))
    submit()
    saved.append(segment(2, 3))
    saved.finish(at: 3)
    submit()
    await writer.flush()
    XCTAssertEqual(attempts, [1, 3])
    XCTAssertEqual(failures, 2)
    XCTAssertFalse(done)
    submit()
    await writer.flush()
    XCTAssertTrue(done)
    let reopened = try await open()
    XCTAssertTrue(reopened.done)
  }
}
