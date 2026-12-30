// LiteRTDemo — conversational chat UI (ChatGPT / Claude style).
//
// A scrolling message list with user/assistant bubbles, attachments (photo,
// microphone audio, and video — sampled to frames), a bottom input bar, and
// live token streaming. Multi-turn over one LiteRTChat conversation (Gemma 4
// E2B, text + image + audio, Metal GPU).

import SwiftUI
import PhotosUI
import CoreTransferable
import UniformTypeIdentifiers
import AudioToolbox
import LiteRTFoundation

private func isModelFile(_ url: URL) -> Bool {
  url.pathExtension == "litertlm"
    && (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeRegular
}

// MARK: - Models

struct ChatMessage: Identifiable {
  enum Role { case user, assistant }
  let id = UUID()
  let role: Role
  var text: String
  var image: Data? = nil
  var videoThumb: Data? = nil
  var hasAudio: Bool = false
  var stats: String? = nil
}

/// A video pulled from the photo library as a temp-file URL (so we can sample
/// frames without loading the whole clip into memory).
struct Movie: Transferable {
  let url: URL
  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(contentType: .movie) { movie in SentTransferredFile(movie.url) } importing: {
      received in
      let copy = FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString + ".mov")
      try? FileManager.default.removeItem(at: copy)
      try FileManager.default.copyItem(at: received.file, to: copy)
      return Movie(url: copy)
    }
  }
}

// MARK: - Root

struct ContentView: View {
  @StateObject private var vm = ChatViewModel()
  @State private var photoItem: PhotosPickerItem?
  @State private var videoItem: PhotosPickerItem?
  @State private var input = "What can you do?"
  @State private var showFM = false
  @State private var showModelPicker = false
  @FocusState private var inputFocused: Bool

  var body: some View {
    chatStack
  }

  // The Easy-mode chat, plus an optional "FM API" cover. Entering FM mode frees
  // the Easy engine (`releaseEngine`) and FM builds its own on demand, so only
  // one multi-GB model is ever resident; leaving it reloads the Easy chat.
  @ViewBuilder private var chatStack: some View {
    let base = VStack(spacing: 0) {
      header
      Divider()
      messageList
      inputBar
    }
    .task { await vm.loadIfNeeded() }
    .onChange(of: photoItem) { item in Task { await vm.attachPhoto(item) } }
    .onChange(of: videoItem) { item in Task { await vm.attachVideo(item) } }
    .sheet(isPresented: $showModelPicker) { ModelPickerView(vm: vm) }

    #if canImport(FoundationModels)
    if #available(iOS 27.0, macOS 27.0, *) {
      base.fullScreenCover(isPresented: $showFM, onDismiss: {
        Task {
          await LiteRTLanguageModel.releaseCachedEngines()  // free FM engine first
          await vm.loadIfNeeded()                           // then reload Easy chat
        }
      }) { FMModeView(catalogModel: vm.source.catalogModel ?? .gemma4_E2B) }
    } else {
      base
    }
    #else
    base
    #endif
  }

  private var header: some View {
    HStack(spacing: 8) {
      Image(systemName: "sparkles").foregroundStyle(.tint)
      Button {
        showModelPicker = true
      } label: {
        HStack(spacing: 4) {
          Text(vm.currentModelName).font(.headline).lineLimit(1)
          Image(systemName: "chevron.down").font(.caption2.bold())
        }
        .foregroundStyle(.primary)
      }
      .disabled(vm.isGenerating || vm.isLoading)
      Spacer()
      fmButton
      switch vm.phase {
      case .loading(let f):
        HStack(spacing: 6) {
          ProgressView().controlSize(.small)
          Text("\(Int(f * 100))%").font(.caption).foregroundStyle(.secondary)
        }
      case .ready: Circle().fill(.green).frame(width: 9, height: 9)
      case .error: Circle().fill(.red).frame(width: 9, height: 9)
      case .idle: EmptyView()
      }
    }
    .padding(.horizontal).padding(.vertical, 10)
  }

  // Opens the FM-API demo. Releases the Easy engine before presenting so FM
  // mode's own engine doesn't load alongside it.
  @ViewBuilder private var fmButton: some View {
    #if canImport(FoundationModels)
    if #available(iOS 27.0, macOS 27.0, *) {
      Button {
        vm.releaseEngine()
        showFM = true
      } label: {
        Label("FM API", systemImage: "cpu").font(.caption.bold())
      }
      .buttonStyle(.bordered).controlSize(.small)
      .disabled(!vm.isReady || vm.isGenerating)
    }
    #endif
  }

  private var messageList: some View {
    ScrollViewReader { proxy in
      ScrollView {
        VStack(spacing: 12) {
          if case .error(let message) = vm.phase {
            Text(message).font(.callout).foregroundStyle(.red).padding()
          }
          ForEach(vm.messages) { MessageBubble(message: $0) }
          if vm.isGenerating, vm.messages.last?.role != .assistant {
            HStack { ProgressView().controlSize(.small); Spacer() }.padding(.horizontal)
          }
          Color.clear.frame(height: 1).id(bottomID)
        }
        .padding(.vertical, 12)
      }
      .scrollDismissesKeyboard(.interactively)
      .onChange(of: vm.scrollTick) { _ in
        withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo(bottomID, anchor: .bottom) }
      }
    }
  }

  private let bottomID = "bottom"

  private var inputBar: some View {
    VStack(spacing: 6) {
      attachmentChips
      HStack(spacing: 12) {
        if vm.supportsImages {
          PhotosPicker(selection: $photoItem, matching: .images) {
            Image(systemName: "photo.on.rectangle")
          }
          PhotosPicker(selection: $videoItem, matching: .videos) {
            Image(systemName: "video")
          }
        }
        if vm.supportsAudio {
          Button { Task { await vm.toggleRecording() } } label: {
            Image(systemName: vm.isRecording ? "stop.circle.fill" : "mic")
              .foregroundStyle(vm.isRecording ? Color.red : Color.accentColor)
          }
        }
        TextField("Message", text: $input, axis: .vertical)
          .textFieldStyle(.plain).lineLimit(1...5)
          .focused($inputFocused)
          .padding(.horizontal, 12).padding(.vertical, 8)
          .background(Color(.secondarySystemBackground))
          .clipShape(RoundedRectangle(cornerRadius: 18))
        Button {
          let text = input
          input = ""
          inputFocused = false  // dismiss the keyboard when generation starts
          Task { await vm.send(text) }
        } label: {
          Image(systemName: "arrow.up.circle.fill").font(.title)
        }
        .disabled(!vm.canSend(text: input))
      }
      .font(.title3)
      .disabled(!vm.isReady)
      .padding(.horizontal).padding(.bottom, 8).padding(.top, 4)
    }
  }

  @ViewBuilder private var attachmentChips: some View {
    if vm.attachedImage != nil || vm.attachedVideoThumb != nil || vm.attachedAudioURL != nil {
      HStack(spacing: 8) {
        if let data = vm.attachedImage, let ui = UIImage(data: data) {
          chip(thumb: ui, label: "Photo") { vm.attachedImage = nil; photoItem = nil }
        }
        if let data = vm.attachedVideoThumb, let ui = UIImage(data: data) {
          chip(thumb: ui, label: "Video", system: "video.fill") {
            vm.clearVideo(); videoItem = nil
          }
        }
        if vm.attachedAudioURL != nil {
          chip(thumb: nil, label: "Audio", system: "waveform") { vm.attachedAudioURL = nil }
        }
        Spacer()
      }
      .padding(.horizontal)
    }
  }

  private func chip(thumb: UIImage?, label: String, system: String = "photo", remove: @escaping () -> Void)
    -> some View
  {
    HStack(spacing: 6) {
      if let thumb {
        Image(uiImage: thumb).resizable().scaledToFill()
          .frame(width: 28, height: 28).clipShape(RoundedRectangle(cornerRadius: 6))
      } else {
        Image(systemName: system)
      }
      Text(label).font(.caption)
      Button(action: remove) { Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary) }
    }
    .padding(.horizontal, 8).padding(.vertical, 4)
    .background(Color(.secondarySystemBackground)).clipShape(Capsule())
  }
}

// MARK: - Bubble

private struct MessageBubble: View {
  let message: ChatMessage

  var body: some View {
    HStack {
      if message.role == .user { Spacer(minLength: 40) }
      VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 6) {
        if let data = message.image ?? message.videoThumb, let ui = UIImage(data: data) {
          ZStack(alignment: .bottomLeading) {
            Image(uiImage: ui).resizable().scaledToFill()
              .frame(maxWidth: 220, maxHeight: 220).clipShape(RoundedRectangle(cornerRadius: 12))
            if message.videoThumb != nil {
              Image(systemName: "play.circle.fill").foregroundStyle(.white).padding(6)
            }
          }
        }
        if message.hasAudio {
          Label("Audio", systemImage: "waveform").font(.caption).foregroundStyle(.secondary)
        }
        if !message.text.isEmpty {
          Text(message.text)
            .padding(.horizontal, 12).padding(.vertical, 8)
            .background(message.role == .user ? Color.accentColor : Color(.secondarySystemBackground))
            .foregroundStyle(message.role == .user ? Color.white : Color.primary)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .textSelection(.enabled)
        }
        if let stats = message.stats {
          Text(stats).font(.caption2.monospaced()).foregroundStyle(.secondary)
        }
      }
      if message.role == .assistant { Spacer(minLength: 40) }
    }
    .padding(.horizontal)
  }
}

// MARK: - Model picker

/// Choose a catalog model, a Hugging Face `.litertlm` repo, or a local file. Also
/// lists the `.litertlm` files already on the device so they can be deleted to
/// reclaim storage.
private struct ModelPickerView: View {
  @ObservedObject var vm: ChatViewModel
  @Environment(\.dismiss) private var dismiss

  @State private var repo = "litert-community/gemma-4-E4B-it-litert-lm"
  @State private var file = "gemma-4-E4B-it.litertlm"
  @State private var multimodal = false
  @State private var showImporter = false
  @State private var docsModels: [DeviceModelFile] = []
  @State private var downloadedModels: [DeviceModelFile] = []
  @State private var pendingDelete: DeviceModelFile?
  @State private var deleteError: String?

  /// One `.litertlm` file sitting on the device, with its size for the "free
  /// space" UX.
  struct DeviceModelFile: Identifiable, Equatable {
    let id: String        // standardized absolute path
    let url: URL
    let name: String
    let byteSize: Int64
    var sizeText: String { ByteCountFormatter.string(fromByteCount: byteSize, countStyle: .file) }
  }

  /// Enumerate the `.litertlm` files on disk: user files pushed into Documents
  /// (via `devicectl device copy to … --destination Documents/X.litertlm`) and
  /// models downloaded into Application Support. Documents files load with
  /// one tap. Either kind of file can be deleted.
  private func scanOnDeviceModels() {
    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
    docsModels = litertlmFiles(in: docs)
    downloadedModels = litertlmFiles(in: try? LiteRTChat.defaultStorageDirectory())
  }

  private func litertlmFiles(in dir: URL?) -> [DeviceModelFile] {
    guard let dir else { return [] }
    let urls = (try? FileManager.default.contentsOfDirectory(
      at: dir, includingPropertiesForKeys: [.fileSizeKey])) ?? []
    return urls
      .filter(isModelFile)
      .map { url in
        let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
        return DeviceModelFile(
          id: url.standardizedFileURL.path, url: url,
          name: url.deletingPathExtension().lastPathComponent, byteSize: Int64(size))
      }
      .sorted { $0.name < $1.name }
  }

  private func isLoaded(_ m: DeviceModelFile) -> Bool { vm.loadedModelPath == m.id }

  private func confirmDelete(_ m: DeviceModelFile) {
    if let err = vm.deleteModelFile(at: m.url) { deleteError = err }
    scanOnDeviceModels()
  }

  var body: some View {
    NavigationStack {
      List {
        Section("Catalog") {
          ForEach(LiteRTModel.allCases, id: \.self) { model in
            let source = ChatViewModel.ModelSource.catalog(model)
            let size = ByteCountFormatter.string(
              fromByteCount: model.approximateBytes, countStyle: .file)
            let supported = model.supportedModalities
            let modalities = [
              "text", supported.contains(.vision) ? "image" : nil,
              supported.contains(.audio) ? "audio" : nil,
            ].compactMap { $0 }.joined(separator: " · ")
            Button { pick(source) } label: {
              row(source.displayName, "\(modalities) · \(size)", selected: vm.source == source)
            }
          }
        }

        if !docsModels.isEmpty {
          Section("On this device (Documents)") {
            ForEach(docsModels) { m in
              Button { pick(.localFile(m.url, multimodal: multimodal)) } label: {
                row(m.name, "local · pushed to Documents · \(m.sizeText)", selected: isLoaded(m))
              }
              .swipeActions(edge: .trailing) {
                Button(role: .destructive) { pendingDelete = m } label: {
                  Label("Delete", systemImage: "trash")
                }
              }
            }
          }
        }

        if !downloadedModels.isEmpty {
          Section {
            ForEach(downloadedModels) { m in
              HStack {
                VStack(alignment: .leading, spacing: 2) {
                  Text(m.name).font(.body).foregroundStyle(.primary).lineLimit(1)
                  Text(isLoaded(m) ? "downloaded · \(m.sizeText) · in use"
                                   : "downloaded · \(m.sizeText)")
                    .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button(role: .destructive) { pendingDelete = m } label: {
                  Image(systemName: "trash").foregroundStyle(.red)
                }
                .buttonStyle(.borderless)
              }
              .swipeActions(edge: .trailing) {
                Button(role: .destructive) { pendingDelete = m } label: {
                  Label("Delete", systemImage: "trash")
                }
              }
            }
          } header: {
            Text("Downloaded models")
          } footer: {
            Text("Delete to free space. Models download again the next time you pick them.")
          }
        }

        Section("Options for downloaded / local models") {
          Toggle("Bring up image / audio towers", isOn: $multimodal)
          Text("Off = text-only (safe default for an unknown model). Turn on only "
            + "if the model ships vision/audio encoders, or loading may fail.")
            .font(.caption).foregroundStyle(.secondary)
        }

        Section("Hugging Face — any .litertlm repo") {
          Button {
            pick(.huggingFace(
              repo: "litert-community/gemma-4-E4B-it-litert-lm",
              file: "gemma-4-E4B-it.litertlm", multimodal: multimodal))
          } label: {
            row("Gemma 4 E4B", "text · ~3.5 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/Falcon3-3B-Instruct-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("Falcon3-3B Instruct", "text · int4 · ~1.9 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/Llama-3.2-3B-Instruct-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("Llama-3.2-3B Instruct", "text · int4 · ~2.1 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/Ministral-3-3B-Instruct-2512-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("Ministral-3-3B Instruct", "text · int4 · ~2.3 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/SmolLM3-3B-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("SmolLM3-3B", "text · int4 · ~1.9 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/OLMo-2-1B-Instruct-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("OLMo-2-1B Instruct", "text · int4 · ~0.9 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "mlboydaisuke/DeepSeek-R1-Distill-Qwen-1.5B-LiteRT",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("DeepSeek-R1-Distill-Qwen-1.5B", "reasoning · int4 · ~1.0 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/Ministral-3-3B-Reasoning-2512",
              file: "model.litertlm", multimodal: false))
          } label: {
            row("Ministral-3-3B Reasoning", "reasoning · int4 · ~2.2 GB · GSM8K 90.7% · downloads on first use", selected: false)
          }
          // Vision-language models — pass multimodal: true so the engine brings up
          // the image tower (.textImage) regardless of the toggle. Attach a photo
          // and ask. fast_vlm bundles (litert-community); single image per chat.
          Button {
            pick(.huggingFace(
              repo: "litert-community/InternVL3-2B",
              file: "InternVL3-2B.litertlm", multimodal: true))
          } label: {
            row("InternVL3-2B · image", "vision · int4 · ~1.4 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/InternVL3-1B",
              file: "InternVL3-1B.litertlm", multimodal: true))
          } label: {
            row("InternVL3-1B · image", "vision · int4 · ~0.7 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/InternVL3_5-2B",
              file: "model.litertlm", multimodal: true))
          } label: {
            row("InternVL3.5-2B · image", "vision · int4 · Qwen3 · ~1.6 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/InternVL3_5-4B",
              file: "model.litertlm", multimodal: true))
          } label: {
            row("InternVL3.5-4B · image", "vision · int4 · Qwen3 · ~3.0 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/LLaVA-OneVision-0.5B",
              file: "LLaVA-OneVision-0.5B.litertlm", multimodal: true))
          } label: {
            row("LLaVA-OneVision-0.5B · image", "vision · int4 · ~0.8 GB · downloads on first use", selected: false)
          }
          Button {
            pick(.huggingFace(
              repo: "litert-community/SmolVLM2-500M",
              file: "SmolVLM2-500M.litertlm", multimodal: true))
          } label: {
            row("SmolVLM2-500M · image", "vision · int4 · ~0.4 GB · downloads on first use", selected: false)
          }
          TextField("owner/repo", text: $repo)
            .textInputAutocapitalization(.never).autocorrectionDisabled().font(.callout)
          TextField("file.litertlm", text: $file)
            .textInputAutocapitalization(.never).autocorrectionDisabled().font(.callout)
          Button("Download & load") {
            pick(.huggingFace(repo: repo, file: file, multimodal: multimodal))
          }
          .disabled(repo.isEmpty || !file.hasSuffix(".litertlm"))
        }

        Section("Local file") {
          Button("Choose a .litertlm…") { showImporter = true }
        }

        Section {
          Text("Text presets (OLMo-2-1B / SmolLM3-3B / Ministral-3-3B / Llama-3.2-3B) and InternVL3-2B "
            + "are verified on device (iPhone 17 Pro). The `· image` presets are vision models — pick one, "
            + "attach a photo, and ask (one image per chat). Other models run through the same engine — "
            + "bring any LiteRT-LM `.litertlm`.")
            .font(.caption).foregroundStyle(.secondary)
        }
      }
      .navigationTitle("Model")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Cancel") { dismiss() } } }
      .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
        if case .success(let url) = result { pick(.localFile(url, multimodal: multimodal)) }
      }
      .onAppear { scanOnDeviceModels() }
      .confirmationDialog(
        "Delete model?",
        isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
        titleVisibility: .visible,
        presenting: pendingDelete
      ) { m in
        Button("Delete \(m.name)", role: .destructive) { confirmDelete(m) }
        Button("Cancel", role: .cancel) {}
      } message: { m in
        Text("Frees \(m.sizeText). A downloaded model re-downloads the next time you "
          + "pick it; a Documents file must be pushed to the device again.")
      }
      .alert(
        "Couldn't delete",
        isPresented: Binding(get: { deleteError != nil }, set: { if !$0 { deleteError = nil } })
      ) {
        Button("OK", role: .cancel) {}
      } message: {
        Text(deleteError ?? "")
      }
    }
  }

  private func pick(_ source: ChatViewModel.ModelSource) {
    dismiss()
    Task { await vm.switchModel(to: source) }
  }

  private func row(_ title: String, _ subtitle: String, selected: Bool) -> some View {
    HStack {
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.body.bold()).foregroundStyle(.primary)
        Text(subtitle).font(.caption).foregroundStyle(.secondary)
      }
      Spacer()
      if selected { Image(systemName: "checkmark").foregroundStyle(.tint) }
    }
  }
}

// MARK: - View model

extension LiteRTModel {
  var demoDisplayName: String {
    switch self {
    case .gemma4_E2B: return "Gemma 4 E2B"
    case .qwen3_0_6B: return "Qwen3 0.6B"
    }
  }
}

@MainActor
final class ChatViewModel: ObservableObject {
  enum Phase: Equatable { case idle, loading(Double), ready, error(String) }

  /// Where the model comes from. Gemma 4 E2B is the default catalog model.
  enum ModelSource: Equatable {
    case catalog(LiteRTModel)
    case huggingFace(repo: String, file: String, multimodal: Bool)
    case localFile(URL, multimodal: Bool)

    var displayName: String {
      switch self {
      case .catalog(let model): return model.demoDisplayName
      case .huggingFace(_, let file, _): return file.replacingOccurrences(of: ".litertlm", with: "")
      case .localFile(let url, _): return url.deletingPathExtension().lastPathComponent
      }
    }

    var catalogModel: LiteRTModel? {
      if case .catalog(let model) = self { return model }
      return nil
    }
  }

  @Published var phase: Phase = .idle
  @Published var source: ModelSource = .catalog(.gemma4_E2B)
  @Published var messages: [ChatMessage] = []
  @Published var attachedImage: Data?
  @Published var attachedVideoFrames: [Data]?
  @Published var attachedVideoThumb: Data?
  @Published var attachedAudioURL: URL?
  @Published var isGenerating = false
  @Published var isRecording = false
  @Published var scrollTick = 0

  var currentModelName: String { source.displayName }

  private var chat: LiteRTChat?
  private var securityScopedURL: URL?
  private let recorder = AudioRecorder()

  var isReady: Bool { if case .ready = phase { return true } else { return false } }
  var supportsImages: Bool { chat?.modalities.contains(.vision) == true }
  var supportsAudio: Bool { chat?.modalities.contains(.audio) == true }

  func canSend(text: String) -> Bool {
    guard isReady, !isGenerating, !isRecording else { return false }
    let hasAttachment = attachedImage != nil || attachedVideoFrames != nil || attachedAudioURL != nil
    return !text.trimmingCharacters(in: .whitespaces).isEmpty || hasAttachment
  }

  func loadIfNeeded() async {
    guard chat == nil, case .idle = phase else { return }
    // LITERT_OPEN_FILE=<name substring> opens straight into a local Documents model
    // (e.g. LITERT_OPEN_FILE=llama → launch directly into Llama chat, no download).
    if let want = ProcessInfo.processInfo.environment["LITERT_OPEN_FILE"],
       let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
       let match = ((try? FileManager.default.contentsOfDirectory(
         at: docs, includingPropertiesForKeys: nil)) ?? [])
         .first(where: { $0.pathExtension == "litertlm"
           && $0.lastPathComponent.range(of: want, options: .caseInsensitive) != nil }) {
      source = .localFile(match, multimodal: false)
    }
    await load(source)
  }

  var isLoading: Bool { if case .loading = phase { return true } else { return false } }

  /// Tear down the current model and load a different source (catalog / Hugging
  /// Face / local file). Chat history is kept. Refuses while a load is in
  /// flight — starting a second multi-GB engine load next to a hung first one
  /// is a guaranteed jetsam.
  func switchModel(to newSource: ModelSource) async {
    guard !isGenerating, !isLoading else { return }
    // The microphone button goes away with the model, so a recording must not outlive it.
    if isRecording {
      recorder.stop()
      isRecording = false
    }
    releaseEngine()
    source = newSource
    await load(newSource)
  }

  /// `runScripts` is false for the reload after a failed turn, so a scripted run
  /// (`LITERT_DEMO` and the like) does not start over each time one of its turns throws.
  private func load(_ src: ModelSource, runScripts: Bool = true) async {
    guard chat == nil else { return }
    phase = .loading(0)
    let onProgress: @Sendable (ModelDownloader.Progress) -> Void = { [weak self] p in
      Task { @MainActor in
        if let self, case .loading = self.phase { self.phase = .loading(p.fraction) }
      }
    }
    // Engine bring-up can fail transiently right after a relaunch, while the
    // previous instance's multi-GB footprint is still being reclaimed (the
    // classic symptom: auto-load fails at launch, works after a crash frees
    // the memory). Give the system a moment and retry before surfacing it.
    let attempts = 3
    for attempt in 1...attempts {
      do {
        let loaded: LiteRTChat
        switch src {
        case .catalog(let model):
          // No prewarm at launch: the init-time warmup conversation is the
          // prime suspect for the relaunch hang (engine conversation creation
          // can block indefinitely while a previous instance's memory is
          // reclaimed). First-turn TTFT pays a little instead.
          loaded = try await LiteRTChat(
            model, modalities: model.supportedModalities, enableBenchmark: true, prewarm: false,
            onDownloadProgress: onProgress)
        case .huggingFace(let repo, let file, let multimodal):
          // Match the conservative config the on-device self-test uses for converted
          // models: text-only, a moderate token budget, and no prewarm — a second
          // warmup conversation trips the runtime's KV-cache buffer copy in
          // CreateNewContext on some converted .litertlm (tensor_buffer error).
          loaded = try await LiteRTChat(
            huggingFaceRepo: repo, fileName: file, modalities: multimodal ? .textImage : [],
            // VLMs need room for the image soft tokens (e.g. LLaVA-OV injects 730) + the
            // prompt + the answer, so give multimodal loads the full 2048-token budget.
            maxTokens: multimodal ? 2048 : 512, enableBenchmark: true, prewarm: false, onDownloadProgress: onProgress)
        case .localFile(let url, let multimodal):
          // Hold the security scope open while the engine has the file mapped.
          _ = url.startAccessingSecurityScopedResource()
          securityScopedURL = url
          // State-carrying hybrid exports (gated-delta / mamba) are CPU-only
          // today: the Metal delegate rejects their INT64 and rank>4 ops and
          // engine creation fails — and a second Engine created right after the
          // failed GPU one hangs in the runtime. So remember GPU-rejected files
          // and go straight to CPU for them on later loads (one app relaunch
          // after the first failed attempt).
          let gpuRejectedKey = "litert.gpuRejected." + url.lastPathComponent
          let cpuFirst = UserDefaults.standard.bool(forKey: gpuRejectedKey)
          do {
            loaded = try await LiteRTChat(
              modelFileURL: url, modalities: multimodal ? .textImage : [],
              // 4096 even for text-only: the #3087 screen-lock repro wants the
              // longest prefill this model allows (8192 is rejected by the E4B
              // .litertlm export: INTERNAL at compiled-model executor line 976).
              maxTokens: 4096, enableBenchmark: true, prewarm: false,
              backend: cpuFirst ? .cpu() : .gpu)
          } catch {
            UserDefaults.standard.set(true, forKey: gpuRejectedKey)
            loaded = try await LiteRTChat(
              modelFileURL: url, modalities: multimodal ? .textImage : [],
              maxTokens: 4096, enableBenchmark: true, prewarm: false,
              backend: .cpu())
          }
        }
        self.chat = loaded
        if !supportsImages {
          attachedImage = nil
          clearVideo()
        }
        if !supportsAudio {
          if isRecording { recorder.stop() }
          isRecording = false
          attachedAudioURL = nil
        }
        phase = .ready
        break
      } catch {
        if attempt < attempts {
          phase = .loading(0)
          try? await Task.sleep(nanoseconds: 2_500_000_000)
        } else {
          phase = .error(error.localizedDescription)
        }
      }
    }
    // Outside the scope of `loaded`: a scripted turn that throws restarts the chat,
    // and that local would keep the old engine resident while the new one loads.
    guard isReady, runScripts else { return }
    let environment = ProcessInfo.processInfo.environment
    if environment["LITERT_DEMO"] != nil { await runDemo() }
    if environment["LITERT_REPRO"] != nil { await runRepro() }
    if environment["LITERT_UI_CHECK"] != nil { await runUICheck() }
  }

  /// A conversation whose turn threw may keep throwing: start a new one on the loaded
  /// model, or load the model again if that throws. The messages stay on
  /// screen; the new conversation has no history.
  private func restartChat(noteIn index: Int) async {
    var restarted = false
    do {
      try await chat?.reset()
      restarted = chat != nil
    } catch {
      reproLog("reset failed: \(error.localizedDescription)")
    }
    if !restarted {
      releaseEngine()
      // Give the native engine a moment to free GPU memory before the next one loads.
      try? await Task.sleep(nanoseconds: 800_000_000)
      await load(source, runScripts: false)
    }
    if isReady {
      messages[index].text += "\nThe chat was restarted. The model no longer remembers earlier messages."
    }
  }

  /// Drop the Easy-mode engine (freeing its weights) and reset to `.idle` so a
  /// later `loadIfNeeded()` rebuilds it. Used when handing memory to FM mode or
  /// before switching models. Chat history (`messages`) is kept.
  func releaseEngine() {
    chat = nil
    phase = .idle
    if let url = securityScopedURL {
      url.stopAccessingSecurityScopedResource()
      securityScopedURL = nil
    }
  }

  // MARK: Model files on disk

  /// Standardized absolute path of the currently loaded model file, or nil when
  /// no engine is up. Lets the picker flag (and safely delete) the model that is
  /// in use right now.
  var loadedModelPath: String? {
    guard let path = chat?.modelPath else { return nil }
    return URL(fileURLWithPath: path).standardizedFileURL.path
  }

  /// Delete a `.litertlm` file. A downloaded one goes with the runtime's caches, which can be as large as the model.
  /// If it is the loaded model, the engine is released first. Returns an error message, or nil on success.
  func deleteModelFile(at url: URL) -> String? {
    if loadedModelPath == url.standardizedFileURL.path { releaseEngine() }
    do {
      let storage = ModelStorage()
      if let entry = try storage.models().first(where: { $0.url.standardizedFileURL == url.standardizedFileURL }) {
        try storage.delete(entry)
      } else {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        guard url.deletingLastPathComponent().standardizedFileURL.path == docs?.standardizedFileURL.path,
              isModelFile(url) else { throw CocoaError(.fileWriteNoPermission) }
        guard unlink(url.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
      }
    } catch {
      return error.localizedDescription
    }
    return nil
  }

  // MARK: Attachments

  func attachPhoto(_ item: PhotosPickerItem?) async {
    guard supportsImages, let item else { return }
    if let data = try? await item.loadTransferable(type: Data.self), supportsImages {
      attachedImage = data
    }
  }

  func attachVideo(_ item: PhotosPickerItem?) async {
    guard supportsImages, let item else { return }
    guard let movie = try? await item.loadTransferable(type: Movie.self) else { return }
    if let frames = try? await VideoFrameSampler.sampleFrames(from: movie.url, count: 4),
      !frames.isEmpty, supportsImages {
      attachedVideoFrames = frames
      attachedVideoThumb = frames.first
    }
    try? FileManager.default.removeItem(at: movie.url)
  }

  func clearVideo() { attachedVideoFrames = nil; attachedVideoThumb = nil }

  func toggleRecording() async {
    if isRecording {
      attachedAudioURL = recorder.stop()
      isRecording = false
    } else {
      guard supportsAudio, await recorder.requestPermission(), supportsAudio else { return }
      if recorder.start() { isRecording = true }
    }
  }

  // MARK: Generation

  func send(_ text: String) async {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard chat != nil, !isGenerating else { return }

    let image = attachedImage
    let frames = attachedVideoFrames
    let videoThumb = attachedVideoThumb
    let audioURL = attachedAudioURL
    if trimmed.isEmpty && image == nil && frames == nil && audioURL == nil { return }

    isGenerating = true
    defer { isGenerating = false }

    attachedImage = nil
    clearVideo()
    attachedAudioURL = nil

    let prompt = trimmed.isEmpty ? defaultPrompt(image: image, frames: frames, audio: audioURL) : trimmed
    messages.append(
      ChatMessage(
        role: .user, text: trimmed, image: image, videoThumb: videoThumb, hasAudio: audioURL != nil))
    scrollTick += 1

    let assistantIndex = messages.count
    messages.append(ChatMessage(role: .assistant, text: ""))

    let start = Date()
    let audio: AudioInput? = audioURL.map { .file($0) }
    var deltaCount = 0
    reproLog("send start, promptChars=\(prompt.count)")
    var turnThrew = false
    do {
      // Bound inside this block: if the restart below has to load the model again, the last
      // reference must be gone, or the old engine stays resident while the new one loads.
      guard let chat else { return }
      for try await delta in chat.stream(prompt, image: image, images: frames ?? [], audio: audio) {
        deltaCount += 1
        if deltaCount == 1 || deltaCount % 25 == 0 {
          reproLog(String(format: "delta #%d at +%.2fs", deltaCount, Date().timeIntervalSince(start)))
        }
        messages[assistantIndex].text += delta
        scrollTick += 1
      }
      if let b = try? chat.lastBenchmark() {
        messages[assistantIndex].stats = String(format: "%.0f tok/s", b.lastDecodeTokensPerSecond)
        reproLog(String(
          format: "stream done: %d deltas in %.2fs, prefill %d tok @ %.0f tok/s, decode %.0f tok/s",
          deltaCount, Date().timeIntervalSince(start), b.lastPrefillTokenCount,
          b.lastPrefillTokensPerSecond, b.lastDecodeTokensPerSecond))
      } else {
        messages[assistantIndex].stats = String(format: "%.1fs", Date().timeIntervalSince(start))
        reproLog(String(format: "stream done: %d deltas in %.2fs", deltaCount, Date().timeIntervalSince(start)))
      }
    } catch {
      messages[assistantIndex].text += "\n[error] \(error.localizedDescription)"
      reproLog("stream error after \(deltaCount) deltas: \(error.localizedDescription)")
      turnThrew = true
    }
    scrollTick += 1
    if turnThrew {
      await restartChat(noteIn: assistantIndex)
      scrollTick += 1
    }
  }

  private func defaultPrompt(image: Data?, frames: [Data]?, audio: URL?) -> String {
    if audio != nil {
      return "Listen to this audio and respond to it. If it asks a question, answer it."
    }
    if frames != nil {
      return "These images are frames sampled from a video in chronological order. "
        + "Describe what is happening in the video."
    }
    if image != nil { return "What is in this photo?" }
    return ""
  }

  /// #3087 repro instrumentation: timestamped lines on stderr (unbuffered, so
  /// they reach `devicectl … launch --console` immediately, unlike stdout).
  /// Active only under LITERT_REPRO so normal demo runs stay quiet.
  nonisolated private func reproLog(_ message: String) {
    guard ProcessInfo.processInfo.environment["LITERT_REPRO"] != nil else { return }
    let line = String(format: "[REPRO %.3f] %@\n", Date().timeIntervalSince1970, message)
    FileHandle.standardError.write(Data(line.utf8))
  }

  /// Auto-repro for LiteRT-LM #3087 (LITERT_REPRO=1): fire one long-prefill
  /// generation a few seconds after load, so the only manual step left is
  /// pressing the side button (screen lock) while prefill is in flight.
  /// Lifecycle observers stamp the lock and the protected-data cutoff into the
  /// log — #3087's wedge correlates with the latter (~10 s after the lock),
  /// not with the lock itself.
  private func runRepro() async {
    let names: [(Notification.Name, String)] = [
      (UIApplication.willResignActiveNotification, "willResignActive (lock/app-switch)"),
      (UIApplication.didBecomeActiveNotification, "didBecomeActive"),
      (UIApplication.didEnterBackgroundNotification, "didEnterBackground"),
      (UIApplication.protectedDataWillBecomeUnavailableNotification,
       "protectedDataWillBecomeUnavailable  <-- #3087 trigger point"),
      (UIApplication.protectedDataDidBecomeAvailableNotification, "protectedDataDidBecomeAvailable"),
    ]
    for (name, label) in names {
      NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) {
        [weak self] _ in self?.reproLog(label)
      }
    }
    // Keep executing ~30 s past a screen lock so mode L can start engine work
    // on an already-locked device, and modes P/D can log past the lock.
    var bgTask: UIBackgroundTaskIdentifier = .invalid
    bgTask = UIApplication.shared.beginBackgroundTask(withName: "repro3087") {
      if bgTask != .invalid { UIApplication.shared.endBackgroundTask(bgTask) }
    }
    let mode = ProcessInfo.processInfo.environment["LITERT_REPRO"] ?? "P"
    reproLog("repro mode \(mode)")
    switch mode {
    case "L":
      // Lock-first: the vibration cue tells the user to lock now; 18 s later
      // (protected data already gone) a text generation starts while locked.
      reproCue("model ready — LOCK THE DEVICE NOW, sending in 18 s")
      try? await Task.sleep(nanoseconds: 18_000_000_000)
      let filler = String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 350)
      await send("Summarize the following text in one short sentence. " + filler)
    case "D":
      // Long decode: ~2.8k-token prefill (~2.5 s) then verbatim repetition
      // decodes for ~a minute, so the protected-data cutoff (~10 s after the
      // user's lock at the cue) reliably lands mid-decode.
      try? await Task.sleep(nanoseconds: 3_000_000_000)
      let filler = String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 280)
      reproCue("sending — LOCK THE DEVICE NOW")
      await send("Repeat the following text word for word: " + filler)
    default:  // "P" / "1": lock lands mid-prefill (~3 s window)
      try? await Task.sleep(nanoseconds: 3_000_000_000)
      let filler = String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 350)
      reproCue("sending — LOCK THE DEVICE NOW")
      await send("Summarize the following text in one short sentence. " + filler)
    }
    reproLog("repro turn finished")
    if bgTask != .invalid { UIApplication.shared.endBackgroundTask(bgTask) }
  }

  /// Vibrate twice so the user knows "press the side button now" without
  /// having to watch the screen, and log the cue.
  private func reproCue(_ message: String) {
    reproLog("CUE (vibrate): \(message)")
    AudioServicesPlaySystemSound(kSystemSoundID_Vibrate)
    Task {
      try? await Task.sleep(nanoseconds: 600_000_000)
      AudioServicesPlaySystemSound(kSystemSoundID_Vibrate)
    }
  }

  /// Auto-demo (LITERT_DEMO=1): a couple of turns so a screen recording / GIF
  /// shows a real multimodal chat without manual input.
  private func runDemo() async {
    // LITERT_DEMO=1 keeps the stock two-turn text+image demo; any other value
    // is used verbatim as a single text prompt (screen-recording demos on
    // text-only models want one longer generation and no image turn).
    let demoEnv = ProcessInfo.processInfo.environment["LITERT_DEMO"] ?? "1"
    guard demoEnv == "1" else {
      await send(demoEnv)
      return
    }
    await send("In one short sentence, what can you do?")
    try? await Task.sleep(nanoseconds: 600_000_000)
    guard supportsImages else {
      await send("Give one example in a short sentence.")
      return
    }
    if let url = Bundle.main.url(forResource: "apple", withExtension: "png"),
      let data = try? Data(contentsOf: url) {
      attachedImage = data
    }
    await send("What is in this photo? Answer in one short sentence.")
  }

  /// UI check (LITERT_UI_CHECK=1): on the normal chat screen, an input over the
  /// model's token budget and then a short turn. Each reply also goes to stdout, to
  /// compare with what the screen shows.
  private func runUICheck() async {
    let sentence = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
    let replies = [
      await uiCheckTurn(String(repeating: sentence, count: 400), label: "long input"),
      await uiCheckTurn("Reply with one short sentence about the sea.", label: "short turn"),
    ]
    let restarted = replies[0].contains("[error] ") && replies[0].contains("The chat was restarted.")
    let answered = !replies[1].isEmpty && !replies[1].contains("[error]")
    print("### UI-CHECK: \(restarted && answered ? "PASS" : "FAIL")")
  }

  private func uiCheckTurn(_ text: String, label: String) async -> String {
    await send(text)
    let reply = messages.last?.text ?? ""
    print("UI: \(label): \(reply)")
    return reply
  }
}
