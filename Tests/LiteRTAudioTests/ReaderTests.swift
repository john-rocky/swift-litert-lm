import XCTest
@testable import LiteRTAudio

final class ReaderTests: XCTestCase {
  func testResumeSkipsEarlierBuffersAndTrimsTheBoundaryBuffer() {
    XCTAssertEqual(resumeOffset(start: 2, timestamp: 1, rate: 44100, count: 512), 512)
    XCTAssertEqual(resumeOffset(start: 2, timestamp: 1.99, rate: 44100, count: 512), 441)
    XCTAssertEqual(resumeOffset(start: 2, timestamp: 1.99999, rate: 44100, count: 512), 1)
    XCTAssertEqual(resumeOffset(start: 2, timestamp: 2, rate: 44100, count: 512), 0)
    XCTAssertEqual(resumeOffset(start: 2, timestamp: 2.01, rate: 44100, count: 512), 0)
  }

  func testConcurrentReadLeavesFirstReaderAlive() async throws {
    let entered = Channel<Bool>(capacity: 1)
    let gate = Channel<Bool>(capacity: 1)
    let iterator = TranscriptionStream { output in
      try await entered.send(true)
      _ = try await gate.next()
      try await output.send(.init(id: 7, text: "", start: 0, end: 1, words: []))
    }.makeAsyncIterator()
    let first = Task { try await iterator.next() }
    _ = try await entered.next()
    do {
      _ = try await iterator.next()
      XCTFail("Accepted overlapping read")
    } catch { XCTAssertTrue(error.localizedDescription.contains("next()")) }
    try await gate.send(true)
    let result = try await first.value
    XCTAssertEqual(result?.id, 7)
    let end = try await iterator.next()
    XCTAssertNil(end)
  }
}
