#if canImport(Darwin)
import XCTest
@testable import LiteRTFoundation

final class ChatStreamTests: XCTestCase {
  private func chat() async throws -> LiteRTChat {
    guard let path = ProcessInfo.processInfo.environment["LITERT_TEST_MODEL"] else {
      throw XCTSkip("Set LITERT_TEST_MODEL to a local text model")
    }
    return try await LiteRTChat(modelFileURL: URL(fileURLWithPath: path), modalities: [], prewarm: false)
  }

  func testStopBeforeAndAfterFirstTokenRequiresReset() async throws {
    let chat = try await chat()
    for immediate in [true, false] {
      var stream = chat.stream("Count from 1 to 500, one number per line.").makeAsyncIterator()
      if !immediate {
        let first = try await stream.next()
        XCTAssertNotNil(first)
      }
      try chat.cancel()
      try chat.cancel()
      do {
        while try await stream.next() != nil {}
        XCTFail("Expected a cancelled turn")
      } catch is CancellationError {}
      XCTAssertThrowsError(try chat.clone())
      XCTAssertThrowsError(try chat.lastBenchmark()) {
        XCTAssertEqual($0 as? LiteRTLMError, .conversation(.notAlive))
      }
      do {
        _ = try await chat.respond("Hello")
        XCTFail("Reused a stopped conversation")
      } catch LiteRTLMError.conversation(.notAlive) {}
      try await chat.reset()
      XCTAssertNoThrow(try chat.clone())
    }
  }

  func testTurnReservedThroughRuntimeFailure() async throws {
    let chat = try await chat()
    let stream = chat.stream(String(repeating: " input", count: 10000))
    XCTAssertThrowsError(try chat.clone())
    let second = chat.stream("Second turn")
    do {
      for try await _ in second {}
      XCTFail("Admitted overlapping turn")
    } catch { XCTAssertTrue(error.localizedDescription.contains("Wait for the answer")) }
    do {
      for try await _ in stream {}
      XCTFail("Expected prompt overflow")
    } catch {}
    try await chat.reset()
    XCTAssertNoThrow(try chat.clone())
  }
}
#endif
