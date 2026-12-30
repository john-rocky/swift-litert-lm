import Foundation

struct Emission: Equatable {
  let id: Int
  let frame: Int
  let duration: Int
}

enum TDT {
  static let blank = 8192
  static let end = 3
  static let logitCount = 8198
  static let rowWidth = 640

  static func decode(
    frames: Int,
    predict: (Int) throws -> Void,
    joint: (Int) throws -> (token: Int, duration: Int)
  ) throws -> [Emission] {
    guard frames > 0 else { return [] }
    try Task.checkCancellation()
    try predict(blank)
    var emissions: [Emission] = []
    var frame = 0
    var onFrame = 0
    for _ in 0..<3750 {
      if frame >= frames { break }
      try Task.checkCancellation()
      let (token, duration) = try joint(frame)
      var advance = duration
      if token == blank {
        advance = max(1, advance)
      } else {
        emissions.append(Emission(id: token, frame: frame, duration: duration))
        if token == end { break }
        try predict(token)
      }
      if advance == 0 {
        onFrame += 1
        if onFrame == 10 { advance = 1 }
      }
      if advance > 0 { onFrame = 0 }
      frame += advance
    }
    return emissions
  }

  static func choice(_ logits: [Float]) -> (token: Int, duration: Int) {
    func argmax(_ range: Range<Int>) -> Int {
      var best = range.lowerBound
      for i in range.dropFirst() {
        if logits[best].isNaN { break }
        if logits[i].isNaN || logits[i] > logits[best] { best = i }
      }
      return best - range.lowerBound
    }
    return (argmax(0..<(blank + 1)), argmax((blank + 1)..<logitCount))
  }
}

struct TDTTokenizer: Sendable {
  private struct File: Decodable {
    struct Model: Decodable { let vocab: [String: Int] }
    struct Token: Decodable { let id: Int; let content: String; let special: Bool }
    struct Decoder: Decodable { let type: String; let replacement: String; let prepend_scheme: String }
    let model: Model
    let added_tokens: [Token]
    let decoder: Decoder
  }

  private let pieces: [Int: String]
  private let special: Set<Int>
  private let marker: String
  private let stripFirst: Bool

  init(url: URL) throws {
    let file = try JSONDecoder().decode(File.self, from: Data(contentsOf: url))
    guard file.decoder.type == "Metaspace", file.decoder.replacement.count == 1,
          ["always", "first", "never"].contains(file.decoder.prepend_scheme) else {
      throw AudioError.message("Unsupported tokenizer decoder")
    }
    var pieces: [Int: String] = [:]
    for (piece, id) in file.model.vocab { pieces[id] = piece }
    for token in file.added_tokens { pieces[token.id] = token.content }
    self.pieces = pieces
    special = Set(file.added_tokens.filter(\.special).map(\.id))
    marker = file.decoder.replacement
    stripFirst = file.decoder.prepend_scheme != "never"
  }

  func segment(_ emissions: [Emission], at position: WindowPosition) -> TranscriptSegment {
    var text = ""
    var words: [TranscriptWord] = []
    var word = ""
    var start: TimeInterval = 0
    var end: TimeInterval = 0
    var first = true

    func finishWord() {
      if !word.isEmpty {
        words.append(TranscriptWord(text: word, start: start, end: end))
        word = ""
      }
    }

    for token in emissions {
      guard !special.contains(token.id), let piece = pieces[token.id] else { continue }
      if piece.hasPrefix("<|") && piece.hasSuffix("|>") { continue }
      let part = piece.replacingOccurrences(of: marker, with: first && stripFirst ? "" : " ")
      first = false
      text += part
      let tokenStart = min(position.end, position.start + Double(token.frame) * 0.08)
      let tokenEnd = min(position.end, position.start + Double(token.frame + token.duration) * 0.08)
      for character in part {
        if character.isWhitespace {
          finishWord()
        } else {
          if word.isEmpty {
            start = tokenStart
            end = tokenEnd
          }
          word.append(character)
          end = max(end, tokenEnd)
        }
      }
    }
    finishWord()
    return position.segment(text: text, words: words)
  }
}
