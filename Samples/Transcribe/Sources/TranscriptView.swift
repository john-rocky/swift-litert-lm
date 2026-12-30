import CoreTransferable
import LiteRTAudio
import SwiftUI
import UniformTypeIdentifiers

private struct TranscriptFile: Transferable {
  let transcript: Transcript
  let format: TranscriptFormat
  let name: String

  static var transferRepresentation: some TransferRepresentation {
    DataRepresentation(exportedContentType: .data) { (file: TranscriptFile) in
      Data(file.transcript.export(as: file.format).utf8)
    }
    .suggestedFileName { $0.name }
  }
}

struct TranscriptView: View {
  let recording: Recording
  @Environment(\.scenePhase) private var scenePhase
  @StateObject private var model = TranscriptModel()
  @ObservedObject private var speech = SpeechModel.shared
  @State private var query = ""
  @State private var searching = false
  @State private var found: Int?

  var body: some View {
    VStack(spacing: 0) {
      header.padding()
      Divider()
      if query.isEmpty { transcript } else { results }
    }
    .navigationTitle(recording.name)
    .navigationBarTitleDisplayMode(.inline)
    .toolbar {
      if model.phase == .done, let transcript = model.transcript {
        Menu("Share", systemImage: "square.and.arrow.up") {
          share(transcript, .srt, "srt", "Subtitles")
          share(transcript, .markdown, "md", "Notes")
          share(transcript, .text, "txt", "Plain text")
        }
      }
    }
    .searchable(text: $query, isPresented: $searching, prompt: "Find a word")
    .onChange(of: scenePhase, initial: true) {
      if scenePhase == .active { model.start(recording) }
      if scenePhase == .background { model.pause() }
    }
    .onDisappear { model.stop() }
  }

  private func share(_ transcript: Transcript, _ format: TranscriptFormat, _ suffix: String, _ title: String) -> some View {
    let file = TranscriptFile(transcript: transcript, format: format, name: recording.name + "." + suffix)
    return ShareLink(item: file, preview: SharePreview(Text(file.name))) { Text(title) }
  }

  private var header: some View {
    VStack(spacing: 6) {
      Text(clock(model.transcribed))
        .font(.system(size: 64, weight: .bold, design: .rounded).monospacedDigit())
      ProgressView(value: min(model.transcribed, recording.duration), total: max(recording.duration, 1))
      HStack {
        Text(status)
        Spacer()
        Text(String(format: "%.1f s", model.elapsed)).monospacedDigit().fontWeight(.semibold)
      }
      .font(.title3)
      if model.saveFailed {
        HStack {
          Text("Couldn’t save transcript.").lineLimit(1)
          Button("Retry") { model.retrySave(recording) }
        }
      }
      if case .failed = model.phase { Button("Try again") { model.start(recording) }.buttonStyle(.borderedProminent) }
    }
  }

  private var status: String {
    switch model.phase {
    case .preparing where speech.progress > 0 && speech.progress < 1:
      return "Downloading the model, \(Int(speech.progress * 100)) %"
    case .preparing: return speech.progress == 1 ? "Preparing speech model" : "Preparing"
    case .running: return "Transcribing \(clock(recording.duration)) of audio"
    case .saving: return model.saveFailed ? clock(recording.duration) + " of audio" : "Saving transcript"
    case .done: return "\(clock(recording.duration)) of audio, done in"
    case .failed(let reason): return reason
    }
  }

  private var transcript: some View {
    ScrollViewReader { proxy in
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 14) {
          ForEach(model.paragraphs.rows) { paragraph in
            HStack(alignment: .firstTextBaseline, spacing: 12) {
              Text(clock(paragraph.start)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
              Text(paragraph.text).foregroundStyle(isPlaying(paragraph) ? Color.accentColor : .primary)
            }
            .contentShape(Rectangle())
            .onTapGesture { model.play(recording, from: paragraph.start) }
            .id(paragraph.id)
          }
        }
        .padding()
      }
      .onChange(of: model.transcribed) {
        if model.phase == .running, found == nil, let last = model.paragraphs.rows.last { proxy.scrollTo(last.id, anchor: .bottom) }
      }
      .onAppear {
        if let found { proxy.scrollTo(found, anchor: .center) }
      }
    }
  }

  private var results: some View {
    List(model.matches(query)) { match in
      Button {
        model.play(recording, from: match.start)
        found = model.paragraphs.rows.last { $0.start <= match.start }?.id
        query = ""
        searching = false
      } label: {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
          Text(clock(match.start)).font(.headline.monospacedDigit())
          Text(match.context).lineLimit(2)
        }
      }
      .foregroundStyle(.primary)
    }
    .listStyle(.plain)
  }

  private func isPlaying(_ paragraph: Paragraphs.Row) -> Bool {
    guard let now = model.playing else { return false }
    return paragraph.start <= now && now < paragraph.end
  }
}
