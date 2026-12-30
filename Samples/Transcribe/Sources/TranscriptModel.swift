import AVFoundation
import LiteRTAudio
import SwiftUI

/// The speech model, loaded once for the app. Loading goes on when the user opens another recording.
@MainActor
final class SpeechModel: ObservableObject {
  static let shared = SpeechModel()
  static let model = AudioModel.parakeetUltra

  @Published private(set) var progress = 0.0
  private var generation = UUID()
  private var ready: Transcriber?
  private var loading: Task<Transcriber, Error>?
  private var stopped: Task<Transcriber, Error>?
  private var paused = false
  private static let downloaded = "speech model downloaded"

  /// Load before a recording is opened, once the model is on the device. The first download waits for a tap.
  func resume() {
    paused = false
    guard stopped != nil || UserDefaults.standard.bool(forKey: Self.downloaded) else { return }
    Task { _ = try? await transcriber() }
  }

  func transcriber() async throws -> Transcriber {
    guard !paused else { throw CancellationError() }
    if let ready { return ready }
    let task = loading ?? load()
    loading = task
    stopped = nil
    do {
      let made = try await task.value
      ready = made
      UserDefaults.standard.set(true, forKey: Self.downloaded)
      return made
    } catch {
      if loading == task { loading = nil }
      throw error
    }
  }

  /// For the background. What is downloaded stays, and the next call goes on from there.
  func pause() {
    paused = true
    guard ready == nil, let loading else { return }
    loading.cancel()
    (stopped, self.loading) = (loading, nil)
  }

  private func load() -> Task<Transcriber, Error> {
    generation = UUID()
    progress = 0
    return Task { [stopped, generation] in
      if let made = try? await stopped?.value { return made }
      try Task.checkCancellation()
      return try await Transcriber(Self.model) { progress in
        Task { @MainActor in
          guard self.generation == generation else { return }
          self.progress = max(self.progress, progress.fraction)
        }
      }
    }
  }
}

@MainActor
final class TranscriptModel: ObservableObject {
  enum Phase: Equatable {
    case preparing
    case running
    case saving
    case done
    case failed(String)
  }

  struct Match: Identifiable {
    let id: Int
    let start: TimeInterval
    let context: String
  }

  @Published private(set) var phase: Phase = .preparing
  @Published private(set) var paragraphs = Paragraphs()
  @Published private(set) var transcribed: TimeInterval = 0
  @Published private(set) var elapsed: TimeInterval = 0
  @Published private(set) var playing: TimeInterval?

  @Published private(set) var saveFailed = false
  private let writer = TranscriptWriter()
  private var saved: SavedTranscript?
  private var words: [TranscriptWord] = []
  var transcript: Transcript? { saved.map { Transcript(segments: $0.segments, processingTime: elapsed) } }
  private var lowercased: [String] = []
  private var work: Task<Void, Never>?
  private var stopped: Task<Void, Never>?
  private var ticker: Task<Void, Never>?
  private var clockStart: (time: ContinuousClock.Instant, elapsed: TimeInterval)?
  private var player: AVPlayer?
  private var observer: Any?

  /// Start, or go on from the end of the last segment.
  func start(_ recording: Recording) {
    guard work == nil, phase != .done else { return }
    work = Task { [stopped] in
      await stopped?.value
      await writer.flush()
      guard !Task.isCancelled, phase != .done else { return }
      if saved?.done == true {
        retrySave(recording)
      } else {
        await run(recording)
      }
    }
  }

  func pause() {
    guard let work else { return }
    work.cancel()
    stopClock()
    (stopped, self.work) = (work, nil)
  }

  private func run(_ recording: Recording) async {
    if phase != .running { phase = .preparing }
    do {
      let restored: SavedTranscript
      if saveFailed, let saved {
        restored = saved
      } else {
        restored = try await TranscriptFiles.shared.open(
          recording.url, revision: SpeechModel.model.revision)
      }
      try Task.checkCancellation()
      saved = restored
      (words, lowercased, paragraphs) = ([], [], Paragraphs())
      show(restored.segments.flatMap(\.words))
      elapsed = restored.elapsed
      transcribed = restored.end
      if restored.done {
        phase = .done
        return
      }
      let transcriber = try await SpeechModel.shared.transcriber()
      try Task.checkCancellation()
      phase = .running
      startClock()
      defer { stopClock() }
      for try await segment in transcriber.transcribe(recording.url, from: transcribed) {
        saved?.append(segment, duration: recording.duration)
        show(segment.words)
        transcribed = segment.end
        checkpoint(recording)
      }
      try Task.checkCancellation()
      transcribed = recording.duration
      stopClock()
      saved?.finish(at: recording.duration)
      phase = .saving
      checkpoint(recording)
      await writer.flush()
    } catch {
      if Task.isCancelled { return }
      phase = .failed(error.localizedDescription)
      work = nil
    }
  }

  private func show(_ added: [TranscriptWord]) {
    words += added
    lowercased += added.map { $0.text.lowercased() }
    paragraphs.append(added)
  }

  func retrySave(_ recording: Recording) {
    saveFailed = false
    checkpoint(recording)
  }

  private func checkpoint(_ recording: Recording) {
    tick()
    saved?.elapsed = elapsed
    guard let saved else { return }
    writer.submit(saved) { snapshot in
      try await TranscriptFiles.shared.save(snapshot, to: recording.url)
    } result: { [weak self] result in
      switch result {
      case .success(let done):
        self?.saveFailed = false
        if done { self?.phase = .done }
      case .failure:
        self?.saveFailed = true
      }
    }
  }

  private func startClock() {
    clockStart = (.now, elapsed)
    ticker = Task {
      while !Task.isCancelled {
        tick()
        try? await Task.sleep(for: .milliseconds(50))
      }
    }
  }

  private func stopClock() {
    tick()
    clockStart = nil
    ticker?.cancel()
  }

  private func tick() {
    guard let clockStart else { return }
    let d = (ContinuousClock.now - clockStart.time).components
    elapsed = clockStart.elapsed + Double(d.seconds) + Double(d.attoseconds) / 1e18
  }

  func matches(_ query: String) -> [Match] {
    let wanted = query.trimmingCharacters(in: .whitespaces).lowercased()
    guard wanted.count > 1 else { return [] }
    let words = self.words, lowercased = self.lowercased
    return words.indices.lazy
      .filter { lowercased[$0].hasPrefix(wanted) }
      .prefix(50)
      .map { i in
        let near = words[max(0, i - 6)...min(words.count - 1, i + 8)]
        return Match(id: i, start: words[i].start, context: near.map(\.text).joined(separator: " "))
      }
  }

  func play(_ recording: Recording, from time: TimeInterval) {
    try? AVAudioSession.sharedInstance().setCategory(.playback)
    let player = self.player ?? AVPlayer(playerItem: AVPlayerItem(asset: Recording.asset(recording.url)))
    if self.player == nil {
      self.player = player
      observer = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 10), queue: .main) { [weak self] now in
        MainActor.assumeIsolated { self?.playing = now.seconds }
      }
    }
    player.seek(to: CMTime(seconds: max(0, time - 0.3), preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    player.play()
  }

  func stop() {
    pause()
    player?.pause()
    if let observer { player?.removeTimeObserver(observer) }
    (player, observer, playing) = (nil, nil, nil)
  }
}
