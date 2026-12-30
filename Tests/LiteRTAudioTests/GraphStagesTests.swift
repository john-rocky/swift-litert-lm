import Foundation
import XCTest
@testable import LiteRTAudio
#if canImport(LiteRTTestRuntime)
import LiteRTGraph
#endif

final class GraphStagesTests: XCTestCase {
  #if canImport(LiteRTTestRuntime)
  func testFirstExistingAliasMustHaveTheRightType() throws {
    let cache = GraphCache()
    let graph = try cache.open(URL(fileURLWithPath: "mel.tflite"), compute: .cpu(threads: 2))
    let samples = [Float(1)][...]
    XCTAssertThrowsError(try graph.write(["audio", "args_0"], samples)) {
      XCTAssertTrue($0.localizedDescription.contains("audio"))
    }
    try graph.write(["missing", "args_0"], samples)
  }

  func testSpeechReopensAfterNativeFailure() throws {
    let cache = GraphCache()
    let url = URL(fileURLWithPath: "mel.tflite")
    let graph = try cache.open(url, compute: .cpu(threads: 2))
    try graph.write(["audio"], Int32(-1))
    try graph.write(["args_0"], [Float(1)][...])
    XCTAssertThrowsError(try graph.run())
    let next = try cache.open(url, compute: .cpu(threads: 2))
    XCTAssertFalse(next === graph)
    try next.write(["audio"], Int32(1))
    try next.write(["args_0"], [Float(1)][...])
    try next.run()
  }
  #endif

  private func stream(preparing: Bool = false) throws -> TranscriptionStream {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let tokenizer = """
    {"model":{"vocab":{}},"added_tokens":[],
     "decoder":{"type":"Metaspace","replacement":"_","prepend_scheme":"never"}}
    """
    try Data(tokenizer.utf8).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let transcriber = try Transcriber(.parakeetUltra, tokenizerURL: url, decoderURL: url,
                                      melURLs: [:], encoderURLs: [:])
    return transcriber.graphTranscription(preparing: preparing) {
      var chunks = [[Float](repeating: 0, count: 1600)].makeIterator()
      return WindowReader { chunks.next() }
    }
  }

  func testSilenceSkipsGraphsExceptDuringPreparation() async throws {
    let iterator = try stream().makeAsyncIterator()
    let segment = try await iterator.next()
    XCTAssertEqual(segment?.text, "")
    XCTAssertEqual(segment?.end, 0.1)
    let end = try await iterator.next()
    XCTAssertNil(end)

    do {
      for try await _ in try stream(preparing: true) {}
      XCTFail("Skipped warmup")
    } catch { XCTAssertTrue(error.localizedDescription.contains("Missing mel graph")) }
  }

  func testCancelledStreamStopsBeforeWarmup() async throws {
    let work = try stream(preparing: true)
    let task = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      for try await _ in work {}
    }
    do {
      try await task.value
      XCTFail("Ignored cancellation")
    } catch { XCTAssertTrue(error is CancellationError) }
  }
}
