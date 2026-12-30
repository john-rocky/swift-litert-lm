import Foundation
import LiteRTAudio

struct SavedTranscript: Codable, Sendable {
  fileprivate let size: Int
  fileprivate let modified: Date
  fileprivate let revision: String
  private(set) var segments: [TranscriptSegment] = []
  private(set) var end: TimeInterval = 0
  var elapsed: TimeInterval = 0
  private(set) var done = false

  private static let tolerance = 0.05

  mutating func append(_ segment: TranscriptSegment, duration: TimeInterval = .infinity) {
    // Resampling can round the final frame past the container duration.
    let limit = segment.end <= duration + Self.tolerance ? duration : .infinity
    let next = segment.indexed(segments.count, endingBy: limit)
    segments.append(next)
    end = next.end
  }

  mutating func finish(at duration: TimeInterval) {
    end = duration
    done = true
  }

  // What a resume relies on. The length in a file's header can be off by seconds, so it proves nothing.
  fileprivate var consistent: Bool {
    guard end.isFinite, end >= 0, elapsed.isFinite, elapsed >= 0 else { return false }
    var previous = segments.first?.start ?? 0
    guard previous >= 0 else { return false }
    for segment in segments {
      guard abs(segment.start - previous) <= Self.tolerance, segment.end >= segment.start else { return false }
      previous = segment.end
    }
    return done || end == previous
  }

  fileprivate mutating func reindex() {
    for i in segments.indices where segments[i].id != i { segments[i] = segments[i].indexed(i) }
  }
}

// Compare and replace on the same actor so another view cannot roll back a checkpoint.
actor TranscriptFiles {
  static let shared = TranscriptFiles()

  enum SaveError: Error { case otherRecording, staleCheckpoint }

  private func identity(_ url: URL, revision: String) throws -> SavedTranscript {
    let info = try FileManager.default.attributesOfItem(atPath: url.path)
    guard let size = info[.size] as? Int, let modified = info[.modificationDate] as? Date else {
      throw CocoaError(.fileReadUnknown)
    }
    return SavedTranscript(size: size, modified: modified, revision: revision)
  }

  private func read(_ file: URL) throws -> SavedTranscript? {
    do {
      var saved = try JSONDecoder().decode(SavedTranscript.self, from: Data(contentsOf: file))
      saved.reindex()
      return saved
    } catch CocoaError.fileReadNoSuchFile { return nil }
  }

  func open(_ url: URL, revision: String) throws -> SavedTranscript {
    let empty = try identity(url, revision: revision)
    let file = url.appendingPathExtension("transcript.json")
    do {
      guard let saved = try read(file) else { return empty }
      if saved.size == empty.size, saved.modified == empty.modified,
         saved.revision == revision || saved.done, saved.consistent { return saved }
    } catch is DecodingError {}
    try FileManager.default.moveItem(at: file, to: file.appendingPathExtension("invalid-\(UUID())"))
    return empty
  }

  func save(_ saved: SavedTranscript, to url: URL) throws {
    let file = url.appendingPathExtension("transcript.json")
    let current = try identity(url, revision: saved.revision)
    guard saved.size == current.size, saved.modified == current.modified else {
      throw SaveError.otherRecording
    }
    if let old = try read(file) {
      guard old.size == saved.size, old.modified == saved.modified,
            old.revision == saved.revision,
            saved.segments.starts(with: old.segments) else { throw SaveError.staleCheckpoint }
      if old.end == saved.end, old.done == saved.done, old.segments == saved.segments { return }
      guard !old.done, saved.end > old.end || saved.done else { throw SaveError.staleCheckpoint }
    }
    try JSONEncoder().encode(saved).write(to: file, options: .atomic)
  }
}

@MainActor
final class TranscriptWriter {
  private var pending: SavedTranscript?
  private var worker: Task<Void, Never>?

  func submit(_ saved: SavedTranscript, write: @escaping (SavedTranscript) async throws -> Void,
              result: @escaping (Result<Bool, Error>) -> Void) {
    pending = saved
    guard worker == nil else { return }
    worker = Task {
      while let next = pending {
        pending = nil
        do {
          try await write(next)
          result(.success(next.done))
        } catch { result(.failure(error)) }
      }
      worker = nil
    }
  }

  func flush() async { await worker?.value }
}
