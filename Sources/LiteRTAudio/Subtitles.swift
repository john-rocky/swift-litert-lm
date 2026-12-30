import Foundation

public struct Subtitle: Equatable, Sendable {
  /// Seconds from the start of the recording.
  public let start: TimeInterval
  public let end: TimeInterval
  public let lines: [String]
  public var text: String { lines.joined(separator: "\n") }
}

public struct SubtitleOptions: Sendable {
  public var maxLineLength: Int
  public var maxCharactersPerSecond: Int

  public init(maxLineLength: Int = 42, maxCharactersPerSecond: Int = 20) {
    self.maxLineLength = maxLineLength
    self.maxCharactersPerSecond = maxCharactersPerSecond
  }
}

public enum TranscriptFormat: Sendable {
  case srt, vtt, text, markdown
}

extension Transcript {
  /// Collect segments received from a transcription stream.
  public init(segments: [TranscriptSegment], processingTime: TimeInterval = 0) {
    self.init(text: segments.lazy.map(\.text).filter { !$0.isEmpty }.joined(separator: " "),
              segments: segments, audioDuration: segments.last?.end ?? 0, processingTime: processingTime)
  }

  /// Reading speed gives way first, then the seven-second cap to cover a long word.
  /// If speech overlaps, cues stay ordered with an 80 ms gap, so later starts can be delayed.
  public func subtitles(_ options: SubtitleOptions = .init()) -> [Subtitle] {
    let width = min(42, max(1, options.maxLineLength))
    let words = pieces(width: width)
    let speed = max(1, min(1000, options.maxCharactersPerSecond))
    let plan = breaks(words, width: width, speed: speed)
    var result: [Subtitle] = []
    var i = 0, earliest = 0
    while i < words.count {
      let (next, split) = (plan[i].next, plan[i].split)
      var first = words[i].start, last = words[i].end
      func line(_ range: Range<Int>) -> String {
        var text = ""
        for k in range {
          if k > range.lowerBound && words[k].space { text += " " }
          text += words[k].text
          first = min(first, words[k].start)
          last = max(last, words[k].end)
        }
        return text
      }
      var lines = [line(i..<split)]
      if split < next { lines.append(line(split..<next)) }
      let length = words[next - 1].right - words[i].left
      let limit = next < words.count ? words[next].start - gap : Int.max
      let reading = max(1000, (length * 1000 + speed - 1) / speed)
      let start = max(earliest, first - 250, min(first, limit - reading))
      let desired = max(start + reading, last + 300)
      let end = max(last, start + 1000, min(start + 7000, limit, desired))
      result.append(Subtitle(start: Double(start) / 1000, end: Double(end) / 1000, lines: lines))
      earliest = end + gap
      i = next
    }
    return result
  }

  public func export(as format: TranscriptFormat, options: SubtitleOptions = .init()) -> String {
    switch format {
    case .text, .markdown:
      var rows: [String] = []
      var count = 0, row = ""
      for segment in segments {
        for word in segment.exportWords {
          if count == 0 && format == .markdown {
            row = "[\(clock(milliseconds(word.start) / 1000))] "
          }
          if count > 0 && !(unspaced(row.last) && unspaced(word.text.first)) { row += " " }
          row += word.text
          count += 1
          if count == 90 || (count >= 40 && punctuation(word.text) == .sentence) {
            rows.append(row)
            count = 0
            row = ""
          }
        }
      }
      if !row.isEmpty { rows.append(row) }
      return rows.joined(separator: "\n\n")
    case .srt, .vtt:
      let vtt = format == .vtt
      func stamp(_ seconds: TimeInterval) -> String {
        let ms = milliseconds(seconds)
        return clock(ms / 1000) + (vtt ? "." : ",") + String(format: "%03d", ms % 1000)
      }
      var output = vtt ? "WEBVTT\n\n" : ""
      for (index, cue) in subtitles(options).enumerated() {
        if !vtt { output += "\(index + 1)\n" }
        output += "\(stamp(cue.start)) --> \(stamp(cue.end))\n"
        let text = vtt ? cue.text.replacingOccurrences(of: "&", with: "&amp;")
          .replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;") : cue.text
        output += text + "\n\n"
      }
      return output
    }
  }
}

private extension TranscriptSegment {
  var exportWords: [TranscriptWord] {
    func parts(_ text: String) -> [Substring] {
      text.split { $0.isWhitespace || $0.unicodeScalars.first?.properties.generalCategory == .control }
    }
    func tokens(_ text: String, from start: Double, to end: Double) -> [TranscriptWord] {
      let tokens = parts(text)
      guard !tokens.isEmpty else { return [] }
      let step = (end - start) / Double(tokens.count)
      return tokens.enumerated().map { i, token in
        TranscriptWord(text: String(token), start: start + Double(i) * step, end: start + Double(i + 1) * step)
      }
    }
    if !words.isEmpty, words.allSatisfy({ !$0.text.isEmpty && $0.text.utf8.allSatisfy { $0 > 32 && $0 < 127 } }) {
      return words
    }
    let timed = words.flatMap { tokens($0.text, from: $0.start, to: $0.end) }
    return timed.isEmpty ? tokens(text, from: start, to: end) : timed
  }
}

private let gap = 80

private func milliseconds(_ seconds: TimeInterval) -> Int {
  guard seconds.isFinite else { return 0 }
  return Int((min(1e12, max(0, seconds)) * 1000).rounded())
}

private func clock(_ seconds: Int) -> String {
  String(format: "%02lld:%02d:%02d", Int64(seconds / 3600), seconds / 60 % 60, seconds % 60)
}

private enum Boundary: Int {
  case plain = 0, smallWord = 2, pause = 4, comma = 6, sentence = 11
}

private func punctuation(_ text: String) -> Boundary {
  guard let tail = text.last, !tail.isLetter else { return .plain }
  let last = text.last { !"\"'”’»)]」』".contains($0) }
  switch last {
  case ".", "?", "!", "。", "！", "？", "…":
    return ["mr.", "mrs.", "dr.", "st."].contains(text.lowercased()) ? .plain : .sentence
  case ",", "，", "、", ";", ":": return .comma
  default: return .plain
  }
}

private func unspaced(_ character: Character?) -> Bool {
  guard let value = character?.unicodeScalars.first?.value else { return false }
  switch value {
  case 0x3000...0x30ff, 0x3400...0x9fff, 0xf900...0xfaff, 0xff01...0xff60, 0x20000...0x323af: return true
  default: return false
  }
}

private let smallWords: Set<String> = ["and", "or", "but", "of", "that", "to", "for", "with", "in", "on"]
private let units: Set<String> = [
  "mm", "cm", "m", "km", "ft", "in", "mi", "mg", "g", "kg", "lb", "lbs", "oz", "ml", "l", "ms", "s",
  "sec", "min", "h", "mph", "km/h", "m/s", "hz", "khz", "w", "kw", "°", "°c", "°f", "%", "percent",
  "meters", "metres", "miles", "kilometers", "kilometres", "kilograms", "seconds", "minutes", "hours"
]

private struct Piece {
  let text: String
  let start, end: Int
  let left, right: Int
  let space: Bool
  let before: Boundary
  let tied: Bool
}

extension Transcript {
  private func pieces(width: Int) -> [Piece] {
    var result: [Piece] = []
    result.reserveCapacity(segments.reduce(0) { $0 + $1.words.count })
    var boundary = Boundary.plain
    var number = false
    for segment in segments {
      for word in segment.exportWords {
        let text = word.text
        let start = milliseconds(word.start)
        let end = max(start, milliseconds(word.end))
        let count = text.count
        let compact = text.utf8.first! >= 0xe3 && unspaced(text.first)
        let space = !(compact && unspaced(result.last?.text.last))
        let lower = text.lowercased()
        let tied = number && units.contains(String(lower.prefix { !",.!?;:".contains($0) }))
        if boundary == .plain {
          if start - (result.last?.end ?? 0) >= 300 { boundary = .pause }
          else if smallWords.contains(lower) { boundary = .smallWord }
        }

        func append(_ part: String, _ length: Int, _ begin: Int, _ finish: Int, first: Bool) {
          let spaced = first && space
          let left = (result.last?.right ?? 0) + (spaced ? 1 : 0)
          result.append(Piece(text: part, start: begin, end: finish,
                              left: left, right: left + length, space: spaced,
                              before: boundary, tied: first && tied))
          boundary = punctuation(part)
        }
        if !compact && count <= width {
          append(text, count, start, end, first: true)
        } else {
          // Interpolate within unspaced text so a long segment can span several cues.
          let step = compact ? 1 : width
          var from = text.startIndex, begin = start
          for offset in stride(from: 0, to: count, by: step) {
            let length = min(step, count - offset)
            let to = text.index(from, offsetBy: length)
            let finish = start + Int(Double(end - start) * Double(offset + length) / Double(count))
            append(String(text[from..<to]), length, begin, finish, first: offset == 0)
            from = to
            begin = finish
          }
        }
        number = text.last?.isNumber == true
      }
    }
    return result
  }
}

private struct Break {
  var cost = Int.max
  var next = 0
  var split = 0
}

// Score whole continuations so a good local break cannot strand the last word.
private func breaks(_ words: [Piece], width: Int, speed: Int) -> [Break] {
  let n = words.count
  var plan = Array(repeating: Break(), count: n + 1)
  plan[n].cost = 0
  for i in words.indices.reversed() {
    var silence = 0, end = 0
    for j in (i + 1)...n {
      let last = words[j - 1]
      let length = last.right - words[i].left
      end = max(end, last.end)
      if length > 2 * width + 1 { break }
      if j > i + 1 && words[i..<j].contains(where: { end - $0.start > 7000 }) { break }
      if j > i + 1 && last.start - words[j - 2].end >= 1200 { silence += 3000 }
      var split = j, layout = 0
      if length > width {
        layout = Int.max
        for k in (i + 1)..<j {
          let first = words[k - 1].right - words[i].left
          let second = last.right - words[k].left
          if first > width { break }
          if second > width || words[k].tied { continue }
          let orphan = k == i + 1 || k == j - 1
          let score = abs(first - second) * 3 - words[k].before.rawValue + (orphan ? 5000 : 0)
          if score < layout { layout = score; split = k }
        }
        if layout == Int.max { break }
      }
      // A sentence can justify another cue by itself. Weaker breaks need a length or time constraint.
      var cost = plan[j].cost + layout + silence + 1000
      if j == i + 1 { cost += 10000 }
      if j < n {
        cost -= words[j].before.rawValue * 100
        if words[j].tied { cost += 100000 }
        let available = words[j].start - gap - words[i].start
        cost += max(0, max(1000, length * 1000 / speed) - available)
      }
      if cost < plan[i].cost { plan[i] = Break(cost: cost, next: j, split: split) }
    }
  }
  return plan
}
