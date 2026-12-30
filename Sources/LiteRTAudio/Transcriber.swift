import Foundation
#if canImport(LiteRTLM)
import LiteRTLM
#endif
#if canImport(LiteRTFoundation)
import LiteRTFoundation
#endif

/// A word and its place in the recording.
public struct TranscriptWord: Codable, Sendable, Equatable {
  /// The word as written, including punctuation.
  public let text: String
  /// When the word starts, in seconds from the start of the file.
  public let start: TimeInterval
  /// When the word ends, in seconds from the start of the file.
  public let end: TimeInterval
}

/// The transcript of one part of a recording.
public struct TranscriptSegment: Codable, Sendable, Identifiable, Equatable {
  /// The position of this segment in the transcript, starting at zero.
  public let id: Int
  /// The text of this segment.
  public let text: String
  /// When the segment starts, in seconds from the start of the file.
  public let start: TimeInterval
  /// When the segment ends, in seconds from the start of the file.
  public let end: TimeInterval
  /// The words in this segment, in order.
  public let words: [TranscriptWord]

  /// Give a resumed segment its position in the combined transcript.
  public func indexed(_ id: Int, endingBy limit: TimeInterval = .infinity) -> Self {
    let clipped = end > limit ? words.map {
      TranscriptWord(text: $0.text, start: min($0.start, limit), end: min($0.end, limit))
    } : words
    return Self(id: id, text: text, start: start, end: min(end, limit), words: clipped)
  }
}

/// The text and timings for a whole recording.
public struct Transcript: Sendable {
  /// The text of all segments joined with spaces.
  public let text: String
  /// The segments in recording order.
  public let segments: [TranscriptSegment]
  /// The time in seconds from the start of the file to the end of the last segment.
  public let audioDuration: TimeInterval
  /// The number of seconds it took to transcribe the recording.
  public let processingTime: TimeInterval

  /// Find words that start with the query, ignoring case and surrounding spaces.
  public func words(matching query: String) -> [TranscriptWord] {
    let prefix = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    guard !prefix.isEmpty else { return [] }
    return segments.flatMap(\.words).filter { $0.text.lowercased().hasPrefix(prefix) }
  }
}

enum AudioError: LocalizedError {
  case message(String)
  case unsupportedPlatform

  var errorDescription: String? {
    switch self {
    case .message(let message): return message
    case .unsupportedPlatform: return "Audio file transcription requires the Apple LiteRT runtime and AVFoundation."
    }
  }
}

/// Speech to text on the device, with a time for every word.
///
/// The models stay loaded for as long as the transcriber lives. It works on one recording at a time: a second
/// stream waits until the first one ends.
public struct Transcriber: Sendable {
  let graphs = LoadedGraphs()
  #if canImport(LiteRTLM)
  private let modelUse = ModelUse()
  #endif
  let model: AudioModel
  let backend: AudioBackend
  let melURLs: [String: URL]
  let encoderURLs: [String: URL]
  let decoderURL: URL
  let tokenizer: TDTTokenizer

  /// Download the model if it is not on the device yet, and load it.
  /// Files stay in Application Support/LiteRTModels. Progress is weighted by the estimated size of each file.
  /// Cancelling the task that reads the transcription stream stops the work.
  public init(
    _ model: AudioModel, backend: AudioBackend = .gpu,
    onProgress: (@Sendable (DownloadProgress) -> Void)? = nil
  ) async throws {
    #if canImport(LiteRTFoundation)
    #if canImport(LiteRTLM)
    let downloadUse = ModelUse()
    defer { withExtendedLifetime(downloadUse) {} }
    #endif
    guard backend.threads > 0 else { throw AudioError.message("CPU thread count must be positive") }
    let directory = try FileManager.default.url(
      for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true
    ).appendingPathComponent("LiteRTModels").appendingPathComponent(model.repository)
    let melNames = model.buckets.map { "\(model.filePrefix)_mel_\($0.label)s.tflite" }
    let encNames = model.buckets.map { model.encoderName($0, backend: backend) }
    let decoder = "\(model.filePrefix)_decoder_i8.tflite"
    let tokenizer = "tokenizer.json"
    let files = model.downloads([tokenizer, decoder] + melNames + encNames)
    let remote = URL(string: "https://huggingface.co/litert-community/")!
      .appendingPathComponent(model.repository).appendingPathComponent("resolve")
      .appendingPathComponent(model.revision)
    onProgress?(DownloadProgress(fraction: 0))
    for file in files {
      try Task.checkCancellation()
      try await ModelDownloader.shared.download(
        from: remote.appendingPathComponent(file.name), to: directory.appendingPathComponent(file.name)
      ) { progress in
        onProgress?(file.progress(progress.fraction))
      }
      onProgress?(file.progress(1))
    }
    let labels = model.buckets.map(\.label)
    try self.init(
      model, tokenizerURL: directory.appendingPathComponent(tokenizer),
      decoderURL: directory.appendingPathComponent(decoder),
      melURLs: Dictionary(uniqueKeysWithValues: zip(labels, melNames.map { directory.appendingPathComponent($0) })),
      encoderURLs: Dictionary(uniqueKeysWithValues: zip(labels, encNames.map { directory.appendingPathComponent($0) })),
      backend: backend
    )
    try await prepare()
    #else
    throw AudioError.unsupportedPlatform
    #endif
  }

  /// Use files that are already on the device. The keys are window lengths in seconds: "5", "7.5", "10", "15",
  /// "20", "25" and "30" for Phonon, whose encoder is the same file for every key, and "30" for Parakeet Ultra.
  public init(
    _ model: AudioModel, tokenizerURL: URL, decoderURL: URL,
    melURLs: [String: URL], encoderURLs: [String: URL], backend: AudioBackend = .gpu
  ) throws {
    guard backend.threads > 0 else { throw AudioError.message("CPU thread count must be positive") }
    self.model = model
    self.backend = backend
    self.melURLs = melURLs
    self.encoderURLs = encoderURLs
    self.decoderURL = decoderURL
    tokenizer = try TDTTokenizer(url: tokenizerURL)
  }

  /// Load the models now, so that the first recording does not wait for them. With Phonon, a small part still loads
  /// when the window length changes.
  public func prepare() async throws {
    #if canImport(LiteRTGraph) && canImport(AVFoundation)
    let silence = graphTranscription(preparing: true, source: {
      var chunks = [[Float](repeating: 0, count: WindowReader.limit)].makeIterator()
      return WindowReader { chunks.next() }
    })
    for try await _ in silence {}
    #endif
  }

  /// Transcribe an audio file, or the sound of a video file. Segments arrive in order while the rest is still being
  /// transcribed. Start at `start` seconds into the file. Segment and word times remain relative to the start
  /// of the file, and segment IDs restart at zero for each stream. Starting at or past the end yields no segments.
  public func transcribe(_ url: URL, from start: TimeInterval = 0) -> TranscriptionStream {
    #if canImport(LiteRTGraph) && canImport(AVFoundation)
    return graphTranscription(source: {
      let reader = try await AudioFileReader(url: url, from: start)
      return WindowReader(origin: reader.origin, read: reader.read)
    })
    #else
    return TranscriptionStream { _ in throw AudioError.unsupportedPlatform }
    #endif
  }

  /// Transcribe a file and return the whole transcript when it is ready.
  public func transcript(of url: URL) async throws -> Transcript {
    let start = ContinuousClock.now
    var segments: [TranscriptSegment] = []
    for try await segment in transcribe(url) { segments.append(segment) }
    let elapsed = (ContinuousClock.now - start).components
    return Transcript(
      text: segments.lazy.map(\.text).filter { !$0.isEmpty }.joined(separator: " "),
      segments: segments, audioDuration: segments.last?.end ?? 0,
      processingTime: Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
    )
  }
}
