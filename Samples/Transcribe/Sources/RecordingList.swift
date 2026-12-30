import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

struct Recording: Identifiable, Hashable {
  let url: URL
  let duration: TimeInterval
  var id: URL { url }
  var name: String { url.deletingPathExtension().lastPathComponent }

  /// Precise timing: without it, a jump in a variable bit rate MP3 can land a second away.
  static func asset(_ url: URL) -> AVURLAsset {
    AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
  }
}

/// The audio files in the app's Documents folder. Add more with the button, or share one from Voice Memos or Files.
struct RecordingList: View {
  @State private var recordings: [Recording] = []
  @State private var path: [Recording] = []
  @State private var importing = false
  @State private var problem: String?
  @State private var pending: Task<Void, Never>?
  @Environment(\.scenePhase) private var scenePhase

  nonisolated private static let documents = URL.documentsDirectory

  var body: some View {
    NavigationStack(path: $path) {
      List(recordings) { recording in
        NavigationLink(value: recording) {
          HStack {
            Text(recording.name).font(.headline)
            Spacer()
            Text(clock(recording.duration)).font(.body.monospacedDigit()).foregroundStyle(.secondary)
          }
          .padding(.vertical, 6)
        }
      }
      .overlay {
        if recordings.isEmpty {
          ContentUnavailableView(
            "No recordings", systemImage: "waveform", description: Text("Add an audio file to transcribe it on this device."))
        }
      }
      .navigationTitle("Recordings")
      .navigationDestination(for: Recording.self) { TranscriptView(recording: $0) }
      .toolbar { Button("Add", systemImage: "plus") { importing = true } }
      .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { add($0) }
      .alert("Could not add the file", isPresented: .constant(problem != nil)) {
        Button("OK") { problem = nil }
      } message: {
        Text(problem ?? "")
      }
      .task { enqueue { await refresh() } }
    }
    .onChange(of: scenePhase, initial: true) {
      if scenePhase == .background { SpeechModel.shared.pause() }
      if scenePhase == .active { SpeechModel.shared.resume() }
    }
    .onOpenURL { add(.success($0), open: true) }
  }

  // Keep name selection, copying and publication in order, including the initial scan.
  private func enqueue(_ operation: @escaping @MainActor () async -> Void) {
    pending = Task { [pending] in
      await pending?.value
      await operation()
    }
  }

  private func add(_ result: Result<URL, Error>, open: Bool = false) {
    enqueue {
      do {
        let source = try result.get()
        let copy = try await Task.detached { try Self.copy(source) }.value
        await refresh()
        if open { path = recordings.filter { $0.url.lastPathComponent == copy.lastPathComponent } }
      } catch {
        problem = error.localizedDescription
      }
    }
  }

  /// Copies a picked file into Documents, under a free name.
  nonisolated private static func copy(_ source: URL) throws -> URL {
    let scoped = source.startAccessingSecurityScopedResource()
    defer { if scoped { source.stopAccessingSecurityScopedResource() } }
    var target = documents.appending(path: source.lastPathComponent)
    var number = 2
    while FileManager.default.fileExists(atPath: target.path) {
      let name = "\(source.deletingPathExtension().lastPathComponent) \(number)"
      target = documents.appending(path: name).appendingPathExtension(source.pathExtension)
      number += 1
    }
    try FileManager.default.copyItem(at: source, to: target)
    return target
  }

  private func refresh() async {
    let files = (try? FileManager.default.contentsOfDirectory(at: Self.documents, includingPropertiesForKeys: nil)) ?? []
    var found: [Recording] = []
    for url in files where UTType(filenameExtension: url.pathExtension)?.conforms(to: .audio) == true {
      guard let length = try? await Recording.asset(url).load(.duration), length.seconds.isFinite else { continue }
      found.append(Recording(url: url, duration: length.seconds))
    }
    recordings = found.sorted { $0.name < $1.name }
  }
}

/// 3725 -> "1:02:05"
func clock(_ seconds: TimeInterval) -> String {
  guard let s = Int(exactly: seconds.rounded()), s >= 0 else { return "--:--" }
  return s >= 3600
    ? String(format: "%lld:%02d:%02d", Int64(s / 3600), s / 60 % 60, s % 60) : String(format: "%d:%02d", s / 60, s % 60)
}
