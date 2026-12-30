import Foundation

struct WindowPosition: Sendable {
  let index: Int
  let offset: Int
  let count: Int
  let origin: TimeInterval
  let isLast: Bool
  var start: TimeInterval { origin + Double(offset) / Double(WindowReader.sampleRate) }
  var end: TimeInterval { origin + Double(offset + count) / Double(WindowReader.sampleRate) }

  func segment(text: String = "", words: [TranscriptWord] = []) -> TranscriptSegment {
    TranscriptSegment(id: index, text: text, start: start, end: end, words: words)
  }
}

struct AudioWindow: Sendable {
  let position: WindowPosition
  let samples: [Float]
}

/// The power of each 20 ms of a window.
struct Loudness: Sendable {
  private let steps: [Float]

  init(_ samples: [Float] = []) {
    let step = WindowReader.sampleRate / 50
    steps = stride(from: 0, to: samples.count, by: step).map { start in
      let part = samples[start..<min(start + step, samples.count)]
      return part.reduce(0) { $0 + $1 * $1 } / Float(part.count)
    }
  }

  /// Whether the loudest 20 ms between two times is within 20 dB of the loudest 20 ms of the
  /// window's last four seconds. A loud voice further back says nothing about the one that speaks now.
  func hasSound(from start: TimeInterval, to end: TimeInterval) -> Bool {
    let first = min(max(0, Int(start * 50)), steps.count)
    let last = min(max(first, Int((end * 50).rounded(.up))), steps.count)
    guard let loudest = steps.suffix(200).max(), let here = steps[first..<last].max() else { return true }
    return here * 100 >= loudest
  }
}

extension TranscriptSegment {
  /// Before a cut, the model sometimes writes a word that nobody has said yet. That word has no punctuation, starts in
  /// the last 0.6 s, and there is no sound at its time.
  func droppingGuess(_ loudness: Loudness) -> TranscriptSegment {
    guard let word = words.last, word.start > self.end - 0.6, word.text.last?.isPunctuation == false,
          text.hasSuffix(word.text), !loudness.hasSound(from: word.start - start, to: word.end - start) else { return self }
    var kept = text.dropLast(word.text.count)
    while kept.last?.isWhitespace == true { kept.removeLast() }
    return TranscriptSegment(id: id, text: String(kept), start: start, end: self.end, words: words.dropLast())
  }
}

struct WindowReader {
  static let sampleRate = 16_000
  static let limit = 479_840
  static let minimum = 320
  /// With less than two seconds at the end of a file, the model tends to write a word that nobody said.
  static let shortestEnd = 2 * sampleRate
  private let origin: TimeInterval
  let read: () throws -> [Float]?
  private var pending: [Float] = []
  private var offset = 0
  private var index = 0
  private var eof = false

  init(origin: TimeInterval = 0, read: @escaping () throws -> [Float]?) {
    self.origin = origin
    self.read = read
  }

  mutating func next() throws -> AudioWindow? {
    while !eof && pending.count <= Self.limit + Self.shortestEnd {
      try Task.checkCancellation()
      if let chunk = try read() { pending.append(contentsOf: chunk) }
      else { eof = true }
    }
    guard !pending.isEmpty else { return nil }
    let count = pending.count > Self.limit ? quietCut() : pending.count
    let position = WindowPosition(index: index, offset: offset, count: count, origin: origin, isLast: eof && count == pending.count)
    let window = AudioWindow(position: position, samples: Array(pending.prefix(count)))
    pending.removeFirst(count)
    offset += count
    index += 1
    return window
  }

  private func quietCut() -> Int {
    // 0.3 s: a pause, not the gap inside a word. After a shorter gap the model tends to write the next word twice.
    let width = Self.sampleRate * 3 / 10
    let start = Self.limit - 5 * Self.sampleRate
    func power(_ i: Int) -> Double {
      let x = Double(pending[i])
      return x.isFinite ? x * x : 0
    }
    var sum = (start..<(start + width)).reduce(0.0) { $0 + power($1) }
    var best = sum
    var center = start + width / 2
    for end in (start + width)..<min(Self.limit, pending.count - Self.shortestEnd) {
      sum += power(end) - power(end - width)
      if sum <= best {
        best = sum
        center = end + 1 - width / 2
      }
    }
    return center
  }
}
