import Foundation
import LiteRTAudio

struct Paragraphs {
  struct Row: Identifiable {
    let id: Int
    let start: TimeInterval
    var end: TimeInterval
    var text: String
  }

  private static let quotes = CharacterSet(charactersIn: "\"'“”‘’«»")
  private(set) var rows: [Row] = []
  private var count = 0

  mutating func append(_ words: [TranscriptWord]) {
    for word in words {
      if count == 0 {
        rows.append(Row(id: rows.count, start: word.start, end: word.end, text: word.text))
      } else {
        rows[rows.count - 1].text += " " + word.text
        rows[rows.count - 1].end = word.end
      }
      count += 1
      if count == 90 || (count >= 40 && endsSentence(word.text)) { count = 0 }
    }
  }

  private func endsSentence(_ text: String) -> Bool {
    let word = text.trimmingCharacters(in: Self.quotes)
    guard let last = word.last, ".?!".contains(last) else { return false }
    return !["mr.", "mrs.", "dr.", "st."].contains(word.lowercased())
  }
}
