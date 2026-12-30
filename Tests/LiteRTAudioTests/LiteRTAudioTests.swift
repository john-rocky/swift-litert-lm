import Foundation
import XCTest
#if canImport(AVFoundation)
import AVFoundation
#endif
@testable import LiteRTAudio

final class LiteRTAudioTests: XCTestCase {
  func testQuietCutsCoverEverySampleOnce() throws {
    let limit = WindowReader.limit
    let firstQuiet = limit - 65_000
    let secondQuiet = firstQuiet + 2_400 + limit - 22_000
    var input = (0..<(limit * 2 + 40_000)).map { 1 + Float($0) / 1_000_000 }
    for start in [firstQuiet, secondQuiet] {
      for i in start..<(start + 4_800) { input[i] = Float(i - start) / 50_000 }
    }

    var offset = 0
    var cutter = WindowReader {
      guard offset < input.count else { return nil }
      let end = min(input.count, offset + 8191)
      defer { offset = end }
      return Array(input[offset..<end])
    }
    var slices: [AudioWindow] = []
    while let window = try cutter.next() { slices.append(window) }

    XCTAssertEqual(slices.map(\.position.offset), [0, firstQuiet + 2_400, secondQuiet + 2_400])
    XCTAssertEqual(slices.map(\.position.index), [0, 1, 2])
    XCTAssertEqual(slices.map(\.position.isLast), [false, false, true])
    XCTAssertTrue(slices.allSatisfy { $0.position.count == $0.samples.count })
    XCTAssertEqual(slices.flatMap(\.samples), input)
  }

  func testEOFDoesNotCutAFullWindowOrDropAShortTail() throws {
    var chunks = [[Float](repeating: 1, count: WindowReader.limit)].makeIterator()
    var cutter = WindowReader { chunks.next() }
    let full = try XCTUnwrap(cutter.next())
    XCTAssertEqual(full.samples.count, WindowReader.limit)
    XCTAssertTrue(full.position.isLast)
    XCTAssertNil(try cutter.next())

    chunks = [[0.25, 0.5]].makeIterator()
    cutter = WindowReader { chunks.next() }
    XCTAssertEqual(try cutter.next()?.samples, [0.25, 0.5])
    XCTAssertNil(try cutter.next())
  }

  func testTheEndOfAFileIsNotCutShort() throws {
    var input = [Float](repeating: 1, count: WindowReader.limit + 8_000)
    for i in (WindowReader.limit - 9_000)..<WindowReader.limit { input[i] = 0 }
    for i in (WindowReader.limit - 50_000)..<(WindowReader.limit - 45_200) { input[i] = 0.1 }
    var chunks = [input].makeIterator()
    var cutter = WindowReader { chunks.next() }
    let first = try XCTUnwrap(cutter.next()), last = try XCTUnwrap(cutter.next())
    XCTAssertEqual(first.samples.count, WindowReader.limit - 47_600)
    XCTAssertEqual([first, last].map(\.position.isLast), [false, true])
    XCTAssertEqual(first.samples + last.samples, input)
    XCTAssertNil(try cutter.next())
  }

  func testBucketBoundaries() {
    let phonon = AudioModel.phonon2_5English.buckets
    XCTAssertEqual(phonon.map(\.capacity), [80_640, 120_320, 160_000, 240_640, 320_000, 400_640, 480_000])
    XCTAssertEqual(phonon.first { $0.capacity >= 80_640 }?.label, "5")
    XCTAssertEqual(phonon.first { $0.capacity >= 80_641 }?.label, "7.5")
    XCTAssertEqual(AudioModel.parakeetUltra.buckets.map(\.capacity), [480_000])
  }

  func testTDTBlankSymbolCapAndEnd() throws {
    let repeated = Array(repeating: (token: 11, duration: 0), count: 10)
    var decisions = ([(token: TDT.blank, duration: 0)] + repeated + [
      (token: 42, duration: 2), (token: TDT.end, duration: 1),
    ]).makeIterator()
    var predictions: [Int] = []
    var frames: [Int] = []
    let emissions = try TDT.decode(frames: 12, predict: { predictions.append($0) }, joint: { frame in
      frames.append(frame)
      return try XCTUnwrap(decisions.next())
    })
    XCTAssertEqual(frames, [0] + Array(repeating: 1, count: 10) + [2, 4])
    XCTAssertEqual(predictions, [TDT.blank] + Array(repeating: 11, count: 10) + [42])
    XCTAssertEqual(emissions, Array(repeating: Emission(id: 11, frame: 1, duration: 0), count: 10) + [
      Emission(id: 42, frame: 2, duration: 2),
      Emission(id: TDT.end, frame: 4, duration: 1),
    ])
  }

  func testTokenizerMatchesPublicDecoderAndTimesWords() throws {
    let url = try XCTUnwrap(Bundle.module.url(forResource: "tokenizer", withExtension: "json", subdirectory: "Fixtures"))
    let tokenizer = try TDTTokenizer(url: url)
    let position = WindowPosition(index: 1, offset: 432_000, count: 16_000, origin: 0, isLast: false)
    let english = [
      Emission(id: 0, frame: 0, duration: 0),
      Emission(id: 506, frame: 0, duration: 2),
      Emission(id: 1497, frame: 2, duration: 1),
      Emission(id: 2569, frame: 3, duration: 2),
      Emission(id: 7877, frame: 5, duration: 1),
      Emission(id: 2, frame: 5, duration: 1),
      Emission(id: 506, frame: 6, duration: 0),
      Emission(id: 506, frame: 6, duration: 2),
      Emission(id: 3, frame: 8, duration: 0),
    ]
    let segment = tokenizer.segment(english, at: position)
    let german = tokenizer.segment([
      Emission(id: 7863, frame: 0, duration: 1),
      Emission(id: 2944, frame: 1, duration: 2),
    ], at: WindowPosition(index: 2, offset: 448_000, count: 16_000, origin: 0, isLast: true))

    let controls = [1, 4, 10, 42, 3].map { Emission(id: $0, frame: 0, duration: 1) }
    XCTAssertEqual(tokenizer.segment(controls, at: position), position.segment())
    XCTAssertEqual([segment.text, german.text].joined(separator: " "), "the budget, the the  über")
    XCTAssertEqual(segment.words.map(\.text), ["the", "budget,", "the", "the"])
    XCTAssertEqual(german.words.map(\.text), ["über"])
    for (word, expected) in zip(segment.words, [(27.0, 27.16), (27.16, 27.48), (27.48, 27.48), (27.48, 27.64)]) {
      XCTAssertEqual(word.start, expected.0, accuracy: 0.000001)
      XCTAssertEqual(word.end, expected.1, accuracy: 0.000001)
    }
    let germanWord = try XCTUnwrap(german.words.first)
    XCTAssertEqual(germanWord.start, 28.08, accuracy: 0.000001)
    XCTAssertEqual(germanWord.end, 28.24, accuracy: 0.000001)

    let transcript = Transcript(text: segment.text, segments: [segment, german], audioDuration: 29, processingTime: 0)
    XCTAssertEqual(transcript.words(matching: " Budget ").map(\.text), ["budget,"])
  }

  func testResumedWindowsKeepFileTimesAndRestartIDs() throws {
    let url = try XCTUnwrap(Bundle.module.url(forResource: "tokenizer", withExtension: "json", subdirectory: "Fixtures"))
    let tokenizer = try TDTTokenizer(url: url)
    let origin = 83.5625
    var chunks = [[Float](repeating: 0, count: WindowReader.limit + 16_000)].makeIterator()
    var reader = WindowReader(origin: origin) { chunks.next() }
    let first = try XCTUnwrap(reader.next()).position
    let second = try XCTUnwrap(reader.next()).position
    XCTAssertEqual(first.index, 0)
    XCTAssertEqual(first.start, origin)
    XCTAssertEqual(first.end, second.start)
    XCTAssertEqual(second.end, origin + Double(WindowReader.limit + 16_000) / 16_000)
    let tokens = [Emission(id: 506, frame: 2, duration: 1)]
    let segment = tokenizer.segment(tokens, at: second)
    XCTAssertEqual(segment.id, 1)
    let word = try XCTUnwrap(segment.words.first)
    XCTAssertEqual(word.start, first.end + 0.16, accuracy: 0.000001)
    XCTAssertEqual(word.end, first.end + 0.24, accuracy: 0.000001)

    var tail = [[Float](repeating: 0, count: second.count)].makeIterator()
    var resumed = WindowReader(origin: first.end) { tail.next() }
    let next = try XCTUnwrap(resumed.next()).position
    XCTAssertEqual(next.index, 0)
    XCTAssertEqual(next.start, segment.start)
    XCTAssertEqual(tokenizer.segment(tokens, at: next).words, segment.words)
    var empty = WindowReader(origin: second.end) { nil }
    XCTAssertNil(try empty.next())
  }

  func testWordEndIsBoundedByShortWindow() throws {
    let url = try XCTUnwrap(Bundle.module.url(forResource: "tokenizer", withExtension: "json", subdirectory: "Fixtures"))
    let tokenizer = try TDTTokenizer(url: url)
    var chunks = [[Float](repeating: 0, count: 8_000)].makeIterator()
    var reader = WindowReader(origin: 45.125) { chunks.next() }
    let position = try XCTUnwrap(reader.next()).position
    let emissions = try TDT.decode(frames: 7, predict: { _ in }, joint: { frame in
      switch frame {
      case 0: return (TDT.blank, 4)
      case 4: return (TDT.blank, 2)
      default:
        XCTAssertEqual(frame, 6)
        return (506, 4)
      }
    })

    let segment = tokenizer.segment(emissions, at: position)
    XCTAssertEqual(segment.start, 45.125)
    XCTAssertEqual(segment.end, 45.625)
    XCTAssertEqual(segment.text, "the")
    let word = try XCTUnwrap(segment.words.first)
    XCTAssertEqual(word.start, 45.605, accuracy: 0.000001)
    XCTAssertEqual(word.end, segment.end, accuracy: 0.000001)
  }

  func testDropsOnlyAGuessedLastWord() {
    var samples = [Float](repeating: 0.5, count: 16_000 * 9)
    samples.append(contentsOf: repeatElement(0.001, count: 16_000))
    let quiet = Loudness(samples)
    func segment(_ last: String, at time: TimeInterval) -> TranscriptSegment {
      let words = [TranscriptWord(text: "said.", start: 108, end: 108.5),
                   TranscriptWord(text: last, start: 100 + time, end: 100.16 + time)]
      return TranscriptSegment(id: 0, text: "said. \(last)", start: 100, end: 110, words: words)
    }

    let dropped = segment("and", at: 9.5).droppingGuess(quiet)
    XCTAssertEqual(dropped.text, "said.")
    XCTAssertEqual(dropped.words.map(\.text), ["said."])
    XCTAssertEqual(dropped.end, 110)
    // Punctuation, an earlier word, and a word with sound at its time all stay.
    XCTAssertEqual(segment("it.", at: 9.5).droppingGuess(quiet).words.count, 2)
    XCTAssertEqual(segment("and", at: 9.2).droppingGuess(quiet).words.count, 2)
    XCTAssertEqual(segment("and", at: 9.5).droppingGuess(Loudness([Float](repeating: 0.5, count: 160_000))).words.count, 2)
    XCTAssertEqual(segment("and", at: 9.5).droppingGuess(Loudness()).words.count, 2)
    // A quiet speaker after a loud one keeps the last word.
    let turns = Loudness([Float](repeating: 0.5, count: 16_000 * 5) + [Float](repeating: 0.02, count: 16_000 * 5))
    XCTAssertEqual(segment("and", at: 9.5).droppingGuess(turns).words.count, 2)
  }

  func testStagesDeliverInOrder() async throws {
    let limit = WindowReader.limit
    let stream = transcriptionStream(source: {
      var chunks = [[Float](repeating: 0, count: limit), [1, 2, 3]].makeIterator()
      return WindowReader { chunks.next() }
    }, makeMel: { { $0 } }, makeEncoder: { { $0 } }, makeDecoder: { { $0.position.segment() } })

    var segments: [TranscriptSegment] = []
    for try await segment in stream { segments.append(segment) }
    XCTAssertEqual(segments.map(\.id), [0, 1])
    XCTAssertEqual(segments.first?.end, segments.last?.start)
    XCTAssertEqual(segments.last?.end, Double(limit + 3) / 16_000)
  }

  func testASecondStreamStartsWhenTheFirstEnds() async throws {
    actor Log {
      private(set) var lines: [String] = []
      func add(_ line: String) { lines.append(line) }
    }
    let turn = Turn()
    let log = Log()
    func stream(_ name: String) -> TranscriptionStream {
      transcriptionStream(source: {
        await log.add("\(name) starts")
        var chunks = [[Float](repeating: 0, count: WindowReader.limit), [1]].makeIterator()
        return WindowReader { chunks.next() }
      }, makeMel: { { $0 } }, makeEncoder: { { $0 } }, makeDecoder: { { $0.position.segment() } })
      .waiting(for: turn)
    }

    let first = stream("first").makeAsyncIterator()
    _ = try await first.next()
    let next = stream("second")
    let second = Task {
      for try await _ in next {}
      await log.add("second ends")
    }
    try await Task.sleep(for: .milliseconds(100))
    let before = await log.lines
    XCTAssertEqual(before, ["first starts"])
    while try await first.next() != nil {}
    try await second.value
    let after = await log.lines
    XCTAssertEqual(after, ["first starts", "second starts", "second ends"])
  }

  func testCancellingQueuedStreamDoesNotWaitForTurn() async throws {
    let turn = Turn()
    try await turn.take()
    let stopped = expectation(description: "The queued stream was cancelled")
    let stream = TranscriptionStream { _ in XCTFail("Started while queued") }.waiting(for: turn)
    let consumer = Task {
      do { _ = try await stream.makeAsyncIterator().next() }
      catch is CancellationError { stopped.fulfill() }
    }
    try await Task.sleep(for: .milliseconds(10))
    consumer.cancel()
    await fulfillment(of: [stopped], timeout: 2)
    await turn.pass()
    try await consumer.value
  }

  func testCancellingConsumerStopsWaitingWorkers() async {
    let started = expectation(description: "The producer started")
    let stopped = expectation(description: "The producer observed cancellation")
    let stream = transcriptionStream(source: {
      started.fulfill()
      do {
        try await Task.sleep(for: .seconds(60))
      } catch is CancellationError {
        stopped.fulfill()
        throw CancellationError()
      }
      return WindowReader { nil }
    }, makeMel: { { $0 } }, makeEncoder: { { $0 } }, makeDecoder: { { $0.position.segment() } })

    let consumer = Task {
      let iterator = stream.makeAsyncIterator()
      do {
        _ = try await iterator.next()
        XCTFail("Expected cancellation")
      } catch {
        XCTAssertTrue(error is CancellationError)
      }
    }
    await fulfillment(of: [started], timeout: 2)
    consumer.cancel()
    await fulfillment(of: [stopped], timeout: 2)
    await consumer.value
  }

  func testAFailedStageReachesASlowReader() async throws {
    struct Broken: Error {}
    let chunk = [Float](repeating: 0, count: WindowReader.limit)
    let stream = transcriptionStream(source: { WindowReader { chunk } }, makeMel: { { $0 } }, makeEncoder: {
      var count = 0
      return { count += 1; if count == 4 { throw Broken() }; return $0 }
    }, makeDecoder: { { $0.position.segment() } })
    let iterator = stream.makeAsyncIterator()
    _ = try await iterator.next()
    try await Task.sleep(for: .milliseconds(200))
    do {
      while try await iterator.next() != nil {}
      XCTFail("Expected the error of the stage")
    } catch { XCTAssertTrue(error is Broken, "\(error)") }
  }

  func testDroppingIteratorReleasesPipelinedWork() async throws {
    final class Lifetime {
      let released: XCTestExpectation
      init(_ released: XCTestExpectation) { self.released = released }
      deinit { released.fulfill() }
    }

    let released = expectation(description: "The source was released")
    let stream = transcriptionStream(source: {
      let lifetime = Lifetime(released)
      let chunk = [Float](repeating: 0, count: WindowReader.limit)
      return WindowReader { withExtendedLifetime(lifetime) { chunk } }
    }, makeMel: { { $0 } }, makeEncoder: { { $0 } }, makeDecoder: { { $0.position.segment() } })

    var iterator: TranscriptionStream.AsyncIterator? = stream.makeAsyncIterator()
    let first = try await iterator?.next()
    XCTAssertEqual(first?.id, 0)
    iterator = nil
    await fulfillment(of: [released], timeout: 2)
  }

  #if canImport(AVFoundation)
  func testReadsAStereoFileAtAnotherSampleRate() async throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2))
    let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 88_200))
    buffer.frameLength = 88_200
    for channel in 0..<2 {
      for i in 0..<88_200 { buffer.floatChannelData?[channel][i] = 0.5 * sin(Float(i) * 2 * .pi * 440 / 44_100) }
    }
    try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)

    let reader = try await AudioFileReader(url: url)
    var samples: [Float] = []
    while let chunk = try reader.read() { samples += chunk }
    XCTAssertEqual(reader.origin, 0)
    XCTAssertEqual(Double(samples.count), 32_000, accuracy: 200)
    let middle = samples[8_000..<24_000]
    XCTAssertEqual(sqrt(middle.reduce(0) { $0 + $1 * $1 } / Float(middle.count)), 0.5 / Float(2).squareRoot(), accuracy: 0.05)

    let resumed = try await AudioFileReader(url: url, from: 1.25)
    var count = 0
    while let chunk = try resumed.read() { count += chunk.count }
    XCTAssertEqual(resumed.origin, 1.25, accuracy: 1.0 / 44_100)
    XCTAssertEqual(Double(count), 12_000, accuracy: 200)
    for start in [2.0, 3.0] {
      let empty = try await AudioFileReader(url: url, from: start)
      XCTAssertNil(try empty.read())
    }
  }
  #endif
}
