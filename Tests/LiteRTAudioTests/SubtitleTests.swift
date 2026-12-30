import XCTest
@testable import LiteRTAudio

final class SubtitleTests: XCTestCase {
  private func transcript(_ words: [TranscriptWord]) -> Transcript {
    Transcript(segments: [TranscriptSegment(id: 0, text: words.map(\.text).joined(separator: " "),
      start: words.first?.start ?? 0, end: words.last?.end ?? 0, words: words)])
  }

  private func spoken(_ text: String, step: Double = 0.4) -> [TranscriptWord] {
    text.split(whereSeparator: \.isWhitespace).enumerated().map { i, part in
      let start = Double(i) * step
      return TranscriptWord(text: String(part), start: start, end: start + step)
    }
  }

  func testFiles() {
    let input = transcript([
      .init(text: "A&B", start: 3599.9996, end: 3600.4),
      .init(text: "<go>.", start: 3600.4, end: 3601.015),
      .init(text: "Try", start: 3662.004, end: 3662.5),
      .init(text: "again!", start: 3662.5, end: 3663.7)
    ])
    XCTAssertEqual(input.export(as: .srt),
      "1\n01:00:00,000 --> 01:00:01,315\nA&B <go>.\n\n2\n01:01:02,004 --> 01:01:04,000\nTry again!\n\n")
    XCTAssertEqual(input.export(as: .vtt),
      "WEBVTT\n\n01:00:00.000 --> 01:00:01.315\nA&amp;B &lt;go&gt;.\n\n01:01:02.004 --> 01:01:04.000\nTry again!\n\n")
  }

  func testParagraphsAcrossSegments() {
    let first = Array(repeating: "rain", count: 39).joined(separator: " ") + " stopped."
    let words = spoken(first + " All clear.")
    let input = Transcript(segments: [transcript(Array(words.prefix(20))).segments[0],
                                     transcript(Array(words.dropFirst(20))).segments[0]])
    XCTAssertEqual(input.export(as: .text), first + "\n\nAll clear.")
    XCTAssertEqual(input.export(as: .markdown), "[00:00:00] " + first + "\n\n[00:00:16] All clear.")
    XCTAssertEqual(input.subtitles().flatMap(\.lines).joined(separator: " "), first + " All clear.")
  }

  func testEmptyAndSingleWord() {
    let empty = Transcript(segments: [])
    XCTAssertTrue(empty.subtitles().isEmpty)
    XCTAssertEqual(empty.export(as: .srt), "")
    XCTAssertEqual(empty.export(as: .vtt), "WEBVTT\n\n")
    XCTAssertEqual(empty.export(as: .text), "")
    XCTAssertEqual(empty.export(as: .markdown), "")
    XCTAssertEqual(transcript(spoken("Ready?")).subtitles(), [Subtitle(start: 0, end: 1, lines: ["Ready?"])])
  }

  func testBoundaryOrder() {
    func first(_ string: String, pause: Double) -> String {
      var words = spoken(string)
      for i in 6..<words.count {
        let w = words[i]
        words[i] = .init(text: w.text, start: w.start + pause, end: w.end + pause)
      }
      return transcript(words).subtitles(.init(maxLineLength: 12))[0].lines.joined(separator: " ")
    }
    XCTAssertEqual(first("we go up now. go on to it, and we go up", pause: 0.3), "we go up now.")
    XCTAssertEqual(first("we go up now, go on to it and we go up", pause: 0.3), "we go up now,")
    XCTAssertEqual(first("we go up now go on up it and we go up", pause: 0.3), "we go up now go on")
    for word in ["and", "of", "that"] {
      XCTAssertEqual(first("we go up now go on up it \(word) we go up", pause: 0.299), "we go up now go on up it")
    }
  }

  func testBalanceAndUnits() {
    let input = transcript(spoken("bring bags with 25 kg of fresh rice now"))
    let lines = input.subtitles(.init(maxLineLength: 24)).flatMap(\.lines)
    XCTAssertEqual(lines.count, 2)
    XCTAssertTrue(lines.contains { $0.contains("25 kg") })
    XCTAssertLessThanOrEqual(abs(lines.first!.count - lines.last!.count), 6)
    let slow = transcript(spoken("we went up to nearly 12 km today", step: 1.1)).subtitles()
    XCTAssertTrue(slow.flatMap(\.lines).contains { $0.contains("12 km") })
    check(slow)
    let many = transcript(spoken("go up go up go up go up go up go up go up go up go up"))
    for cue in many.subtitles(.init(maxLineLength: 12)) {
      XCTAssertTrue(cue.lines.allSatisfy { $0.contains(" ") })
    }
  }

  func testAccentsAndUnspacedText() {
    let phrase = "cafe\u{301} déjà été ici"
    XCTAssertEqual(transcript(spoken(phrase)).subtitles(.init(maxLineLength: 9)).flatMap(\.lines), ["café déjà", "été ici"])
    let text = String(repeating: "雨の音が聞こえます。", count: 14)
    let cues = transcript(spoken(text, step: 12)).subtitles()
    XCTAssertGreaterThan(cues.count, 1)
    XCTAssertEqual(cues.flatMap(\.lines).joined(), text)
    XCTAssertTrue(cues.flatMap(\.lines).allSatisfy { $0.count <= 42 })
    let adjacent = transcript(spoken("雨の 音が 聞こえます。"))
    XCTAssertEqual(adjacent.export(as: .text), "雨の音が聞こえます。")
    XCTAssertEqual(adjacent.subtitles().first?.text, "雨の音が聞こえます。")
  }

  func testReadingTimeAndSilence() {
    let fast = transcript(spoken("These words are spoken very quickly.", step: 0.1)).subtitles()[0]
    XCTAssertLessThanOrEqual(Double(fast.text.count) / (fast.end - fast.start), 20)
    let slow = transcript(spoken("Hold it", step: 0.9)).subtitles()[0]
    XCTAssertEqual(slow.end, 2.1, accuracy: 0.001)
    let continuous = transcript(spoken("Hold it. Move on.", step: 0.7)).subtitles()
    XCTAssertEqual(continuous.count, 2)
    XCTAssertEqual(continuous[1].start - continuous[0].end, 0.08, accuracy: 0.001)
  }

  func testEqualAndReversedTimes() {
    let words = (0..<45).map { i in
      TranscriptWord(text: "again", start: i.isMultiple(of: 2) ? 0.9 : 0.89, end: 0.89)
    }
    let cues = transcript(words).subtitles()
    XCTAssertEqual(cues.flatMap(\.lines).joined(separator: " "), words.map(\.text).joined(separator: " "))
    check(cues)
  }

  private func check(_ cues: [Subtitle]) {
    var previous = -1.0
    for cue in cues {
      XCTAssertGreaterThan(cue.start, previous)
      XCTAssertGreaterThanOrEqual(cue.end - cue.start, 0.9999)
      XCTAssertLessThanOrEqual(cue.end - cue.start, 7.0001)
      XCTAssertTrue((1...2).contains(cue.lines.count))
      XCTAssertTrue(cue.lines.allSatisfy { !$0.isEmpty && $0.count <= 42 })
      previous = cue.end
    }
  }

  func testSpokenNotes() {
    let text = """
      So, uh, we got there just before the rain. I was going to, well, I thought we could walk.
      But the path was under water. The whole thing, right up to the gate.
      We waited in the café for a bit. The map said 12 km to the coast.
      It felt like a lot more. I mean, we had all those bags.
      Then the clouds broke, and we set off again. There was this sound behind the trees.
      At first I thought it was the wind. No, no, it was the tide coming in.
      You could hear it from the road. We took the steps down to the beach.
      And there it was, just miles of sand. We sat down and took our shoes off.
      I think we stayed for an hour. Maybe two, actually.
      By then the sky was clear. We walked back along the ridge.
      """
    let words = spoken(text)
    let cues = transcript(words).subtitles()
    XCTAssertEqual(cues.count, 20)
    check(cues)
    XCTAssertEqual(cues.flatMap(\.lines).joined(separator: " "), words.map(\.text).joined(separator: " "))
    for cue in cues {
      XCTAssertLessThanOrEqual(Double(cue.text.count) / (cue.end - cue.start), 20.01)
      XCTAssertTrue(cue.lines.allSatisfy { $0.contains(" ") })
    }
  }

  func testHour() {
    let phrase = ["rain", "fell", "over", "the", "water", "and", "the", "waves", "rose", "again."]
    let words = (0..<10800).map { i in
      TranscriptWord(text: phrase[i % phrase.count], start: Double(i) / 3, end: Double(i + 1) / 3)
    }
    let input = transcript(words)
    var cues: [Subtitle] = []
    // Repeat to separate processing time from scheduling delays on shared hosts.
    let times = (0..<5).map { _ in
      ContinuousClock().measure { cues = input.subtitles() }
    }
    print("Hour of speech, \(cues.count) cues in \(times)")
    check(cues)
    XCTAssertEqual(cues.flatMap(\.lines).joined(separator: " "), input.text)
    XCTAssertEqual(cues.last?.end ?? 0, 3600.3, accuracy: 0.001)
    #if !DEBUG
    XCTAssertLessThan(times.min()!, .milliseconds(50))
    #endif
  }
}

extension SubtitleTests {
  func testTextWithoutWordsAndEmbeddedSeparators() throws {
    let input = Transcript(segments: [
      .init(id: 0, text: "First\n\nline", start: 2, end: 4, words: []),
      transcript([.init(text: "next\r\n\n\u{2028}part", start: 6, end: 7),
                  .init(text: " \r ", start: 7, end: 8)]).segments[0]
    ])
    for format in [TranscriptFormat.srt, .vtt, .markdown, .text] {
      let text = input.export(as: format)
      XCTAssertTrue(text.contains("First line"))
      XCTAssertTrue(text.contains("next part"))
    }
    XCTAssertEqual(input.subtitles().first?.start, 2)
    XCTAssertTrue(input.subtitles().flatMap(\.lines).allSatisfy { !$0.contains(where: \.isNewline) })
  }

  func testBackwardsWordTimesRespectDurationLimit() {
    let cues = transcript([.init(text: "first", start: 10, end: 10.4),
                           .init(text: "second", start: 0, end: 0.4)]).subtitles()
    XCTAssertEqual(cues.map(\.text), ["first", "second"])
    check(cues)
  }

  func testCueIncludesEarlierLongWordAndBackwardsStart() throws {
    let words = [TranscriptWord(text: "long", start: 10, end: 15), .init(text: "tail", start: 9, end: 9.5)]
    let cue = try XCTUnwrap(transcript(words).subtitles().first)
    XCTAssertEqual(cue.text, "long tail")
    XCTAssertLessThanOrEqual(cue.start, 9)
    XCTAssertGreaterThanOrEqual(cue.end, 15)
    let long = transcript([.init(text: "held", start: 1, end: 12)]).subtitles()
    XCTAssertGreaterThanOrEqual(try XCTUnwrap(long.first).end, 12)
  }
}
