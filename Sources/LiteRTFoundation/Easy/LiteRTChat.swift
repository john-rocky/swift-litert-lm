// swift-litert-lm — Easy mode (`LiteRTChat`)
//
// The 10-minute on-ramp: pick a model, get a chat. `LiteRTChat` owns every part
// of running Gemma 4 on iPhone that is otherwise a multi-day yak-shave —
// downloading the right `.litertlm`, refusing to load on a device that would
// jetsam, bringing up the Metal GPU backend (and the vision/audio towers you
// ask for), and streaming tokens.
//
//   let chat = try await LiteRTChat(.gemma4_E2B)
//   for try await token in chat.stream("Describe this", image: jpeg) { print(token) }

import Foundation
@_exported import LiteRTLM  // re-export Message/Content/etc. for callers

/// Audio input for a multimodal turn.
public enum AudioInput: Sendable {
  /// Raw audio bytes (e.g. a WAV file's contents).
  case data(Data)
  /// An absolute file URL to an audio file.
  case file(URL)

  var content: Content {
    switch self {
    case .data(let d): return .audioData(d)
    case .file(let url): return .audioFile(url.path)
    }
  }
}

/// A ready-to-use LiteRT-LM chat session backed by the Metal GPU.
///
/// It is `Sendable`: keep it in a `@MainActor` view model and call it from there.
public final class LiteRTChat: @unchecked Sendable {

  /// The catalog model this session is running, or `nil` for a local file or
  /// another Hugging Face repo.
  public let model: LiteRTModel?
  /// The modalities actually brought up for this session.
  public let modalities: Modality
  /// Absolute path to the loaded model file.
  public let modelPath: String

  private let engine: Engine
  private let conversationConfig: ConversationConfig
  // `lock` guards `current`, the only state that changes. That makes the class safe to send.
  private let lock = NSLock()
  private var current: Conversation
  private var conversation: Conversation { lock.withLock { current } }

  // MARK: Lifecycle

  /// Bring up a chat session, downloading the model on first use.
  ///
  /// - Parameters:
  ///   - model: Which catalog model to run.
  ///   - modalities: Towers to enable. Defaults to the model's `defaultModalities`.
  ///     Requesting an unsupported vision or audio tower throws `LiteRTChatError`.
  ///   - storageDirectory: Where to keep the downloaded model. Defaults to
  ///     Application Support/LiteRTModels (persistent, excluded from backup).
  ///   - allowUnsafeMemory: Bypass the device-RAM safety check. Off by default —
  ///     Easy mode refuses to load on a device that would likely jetsam mid-run.
  ///   - enableBenchmark: Turn on the engine's benchmark instrumentation so
  ///     `lastBenchmark()` reports real prefill/decode tokens-per-second.
  ///   - speculativeDecoding: Use the model's multi-token-prediction (MTP) drafter.
  ///     Off by default — measured on LiteRT-LM v0.13.1, enabling it was flaky and
  ///     gave no decode speedup for Gemma 4 E2B.
  ///   - sampler: Sampling configuration for generation. Defaults to a balanced
  ///     chat sampler. (A non-nil sampler also avoids a benchmark-mode crash.)
  ///   - prewarm: Run a tiny throwaway generation during setup, so the user's first
  ///     message is not the engine's first generation. On by default.
  ///   - onDownloadProgress: Called on the first run as the model downloads.
  /// - Throws: `LiteRTChatError` for memory/availability problems, `LiteRTLMError`
  ///   for engine failures, or a download error.
  public convenience init(
    _ model: LiteRTModel,
    modalities: Modality? = nil,
    storageDirectory: URL? = nil,
    allowUnsafeMemory: Bool = false,
    enableBenchmark: Bool = false,
    speculativeDecoding: Bool = false,
    sampler: SamplerConfig? = nil,
    prewarm: Bool = true,
    onDownloadProgress: (@Sendable (ModelDownloader.Progress) -> Void)? = nil
  ) async throws {
    let requested = modalities ?? model.defaultModalities
    let supported = model.supportedModalities
    try Self.checkModalities(requested, enabled: supported)
    let wanted = requested.intersection(supported)

    // Memory gate: refuse rather than let the OS kill us partway through a load.
    if !allowUnsafeMemory {
      let ram = Int64(ProcessInfo.processInfo.physicalMemory)
      if ram < model.minimumDeviceRAM {
        throw LiteRTChatError.insufficientMemory(
          haveBytes: ram, needBytes: model.minimumDeviceRAM)
      }
    }

    let path = try await LiteRTChat.ensureModel(
      model, storageDirectory: storageDirectory, onProgress: onDownloadProgress)

    ExperimentalFlags.optIntoExperimentalAPIs()
    if enableBenchmark { ExperimentalFlags.enableBenchmark = true }

    // Gemma 4's variable-resolution vision: cap per-image visual tokens to keep
    // the GPU working set bounded. Applied per conversation, not via the
    // process-wide flag.
    let conversationVisualTokenBudget =
      wanted.contains(.vision) ? model.defaultVisualTokenBudget : nil

    let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
    // Each tower's backend is dictated by the model's section constraints, not a
    // free choice: e.g. Gemma 4 E2B's audio encoder is CPU-only (see catalog).
    let config = try EngineConfig(
      modelPath: path,
      backend: .gpu,
      visionBackend: wanted.contains(.vision) ? model.visionBackend : nil,
      audioBackend: wanted.contains(.audio) ? model.audioBackend : nil,
      maxNumTokens: model.defaultMaxTokens,
      cacheDir: caches?.path,
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: speculativeDecoding ? .on : .off),
      // Reserve multiple vision slots when the runtime uses the legacy image limit.
      maxNumImages: wanted.contains(.vision) ? 16 : nil
    )
    let engine = Engine(engineConfig: config)
    try await engine.initialize()  // runs on the engine actor, off the main thread

    // A balanced default sampler unless the caller supplied one.
    let activeSampler = try sampler ?? SamplerConfig(topK: 40, topP: 0.95, temperature: 0.8)

    // Prewarm on a throwaway conversation (see the `prewarm` parameter). Doing it here,
    // on a separate conversation (same sampler — a non-nil sampler avoids the
    // benchmark-mode crash), keeps the user's real conversation history clean.
    if prewarm {
      let warmup = try await engine.createConversation(
        with: ConversationConfig(
          samplerConfig: activeSampler, visualTokenBudget: conversationVisualTokenBudget))
      defer { warmup.close() }
      for try await _ in warmup.sendMessageStream(Message("Hi")) {}
    }

    let conversationConfig = ConversationConfig(
      samplerConfig: activeSampler, visualTokenBudget: conversationVisualTokenBudget)
    let conversation = try await engine.createConversation(with: conversationConfig)

    self.init(
      model: model, modalities: wanted, modelPath: path,
      engine: engine, conversationConfig: conversationConfig, conversation: conversation)
  }

  /// Bring up a chat session from a **local `.litertlm` file** — no catalog, no
  /// download. The fast path for experimenting with your own (e.g. fine-tuned)
  /// models: drop the file in the app bundle, push it with `devicectl`, or import
  /// it via the Files app, then load it straight by URL.
  ///
  /// - Parameters:
  ///   - modelFileURL: Absolute file URL of an on-disk `.litertlm`.
  ///   - modalities: Towers to bring up. Defaults to `.all`; only the ones the
  ///     model actually contains will work.
  ///   - visionBackend / audioBackend: Backend for each encoder tower. Default
  ///     `.cpu()` (the safe choice — Gemma 4's vision/audio must run on CPU).
  ///   - visualTokenBudget: Per-image visual-token cap (nil = engine default).
  ///   - maxTokens: KV/context budget.
  ///   - minimumDeviceRAM: If set, refuse to load on a device with less RAM.
  ///   - enableBenchmark / speculativeDecoding / sampler / prewarm: as the
  ///     catalog initializer.
  ///   - thinking: Thinking/reasoning configuration for the conversation
  ///     (v0.15.0+ runtime). `nil` leaves the engine default (off).
  public convenience init(
    modelFileURL url: URL,
    modalities: Modality = .all,
    visionBackend: Backend = .cpu(),
    audioBackend: Backend = .cpu(),
    visualTokenBudget: Int32? = nil,
    maxTokens: Int = 2048,
    minimumDeviceRAM: Int64? = nil,
    enableBenchmark: Bool = false,
    speculativeDecoding: Bool = false,
    sampler: SamplerConfig? = nil,
    prewarm: Bool = true,
    thinking: ThinkingConfig? = nil,
    backend: Backend = .gpu
  ) async throws {
    if let need = minimumDeviceRAM {
      let ram = Int64(ProcessInfo.processInfo.physicalMemory)
      if ram < need {
        throw LiteRTChatError.insufficientMemory(haveBytes: ram, needBytes: need)
      }
    }
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw LiteRTChatError.modelFileNotFound(url)
    }

    ExperimentalFlags.optIntoExperimentalAPIs()
    if enableBenchmark { ExperimentalFlags.enableBenchmark = true }

    // Applied per conversation, not via the process-wide flag.
    let conversationVisualTokenBudget =
      modalities.contains(.vision) ? visualTokenBudget : nil

    let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
    let config = try EngineConfig(
      modelPath: url.path,
      backend: backend,
      visionBackend: modalities.contains(.vision) ? visionBackend : nil,
      audioBackend: modalities.contains(.audio) ? audioBackend : nil,
      maxNumTokens: maxTokens,
      cacheDir: caches?.path,
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: speculativeDecoding ? .on : .off),
      // Reserve multiple vision slots when the runtime uses the legacy image limit.
      maxNumImages: modalities.contains(.vision) ? 16 : nil
    )
    let engine = Engine(engineConfig: config)
    try await engine.initialize()

    let activeSampler = try sampler ?? SamplerConfig(topK: 40, topP: 0.95, temperature: 0.8)
    if prewarm {
      let warmup = try await engine.createConversation(
        with: ConversationConfig(
          samplerConfig: activeSampler, visualTokenBudget: conversationVisualTokenBudget))
      defer { warmup.close() }
      for try await _ in warmup.sendMessageStream(Message("Hi")) {}
    }
    let conversationConfig = ConversationConfig(
      samplerConfig: activeSampler, thinkingConfig: thinking,
      visualTokenBudget: conversationVisualTokenBudget)
    let conversation = try await engine.createConversation(with: conversationConfig)

    self.init(
      model: nil, modalities: modalities, modelPath: url.path,
      engine: engine, conversationConfig: conversationConfig, conversation: conversation)
  }

  /// Bring up a chat session from **any Hugging Face repo** that hosts a
  /// `.litertlm` — downloaded on first use, then run. Lets you try any community
  /// model (e.g. `litert-community/gemma-4-E4B-it-litert-lm`) without a catalog
  /// entry.
  ///
  /// - Parameters:
  ///   - huggingFaceRepo: e.g. `"litert-community/gemma-4-E4B-it-litert-lm"`.
  ///   - fileName: the `.litertlm` file in that repo (a repo may host several).
  ///   - revision: git revision / branch (default `main`).
  ///   - modalities: defaults to **text-only** (`[]`) — the safe choice for an
  ///     unknown model; pass `.all` (or `.textImage`) only if you know the model
  ///     ships those encoders, or engine init may refuse.
  ///   - (other parameters as `init(modelFileURL:)`.)
  public convenience init(
    huggingFaceRepo: String,
    fileName: String,
    revision: String = "main",
    modalities: Modality = [],
    visionBackend: Backend = .cpu(),
    audioBackend: Backend = .cpu(),
    visualTokenBudget: Int32? = nil,
    maxTokens: Int = 2048,
    minimumDeviceRAM: Int64? = nil,
    storageDirectory: URL? = nil,
    enableBenchmark: Bool = false,
    speculativeDecoding: Bool = false,
    sampler: SamplerConfig? = nil,
    prewarm: Bool = true,
    onDownloadProgress: (@Sendable (ModelDownloader.Progress) -> Void)? = nil
  ) async throws {
    guard
      let url = URL(
        string: "https://huggingface.co/\(huggingFaceRepo)/resolve/\(revision)/\(fileName)?download=true")
    else {
      throw LiteRTChatError.modelFileNotFound(URL(fileURLWithPath: fileName))
    }
    let dir = try storageDirectory ?? Self.defaultStorageDirectory()
    let dest = dir.appendingPathComponent(fileName)
    try await ModelDownloader.shared.download(
      from: url, to: dest, expectedBytes: nil, onProgress: onDownloadProgress)
    try await self.init(
      modelFileURL: dest, modalities: modalities,
      visionBackend: visionBackend, audioBackend: audioBackend,
      visualTokenBudget: visualTokenBudget, maxTokens: maxTokens,
      minimumDeviceRAM: minimumDeviceRAM, enableBenchmark: enableBenchmark,
      speculativeDecoding: speculativeDecoding, sampler: sampler, prewarm: prewarm)
  }

  private init(
    model: LiteRTModel?, modalities: Modality, modelPath: String,
    engine: Engine, conversationConfig: ConversationConfig, conversation: Conversation
  ) {
    self.model = model
    self.modalities = modalities
    self.modelPath = modelPath
    self.engine = engine
    self.conversationConfig = conversationConfig
    self.current = conversation
  }

  // MARK: Generation

  private static func checkModalities(_ requested: Modality, enabled: Modality) throws {
    if requested.contains(.vision), !enabled.contains(.vision) {
      throw LiteRTChatError.unsupportedImageInput
    }
    if requested.contains(.audio), !enabled.contains(.audio) {
      throw LiteRTChatError.unsupportedAudioInput
    }
  }

  /// Stream a response token-by-token. Each yielded value is the next text delta.
  /// Iteration throws `LiteRTChatError` if an attachment requires a disabled tower.
  ///
  /// - Parameters:
  ///   - prompt: The user's text.
  ///   - image: Optional image bytes (PNG/JPEG). Requires the vision tower.
  ///   - images: Optional multiple images (e.g. sampled video frames). Each costs
  ///     visual tokens — keep the count small. Requires the vision tower.
  ///   - audio: Optional audio input. Requires the audio tower.
  public func stream(
    _ prompt: String, image: Data? = nil, images: [Data] = [], audio: AudioInput? = nil
  ) -> AsyncThrowingStream<String, Error> {
    stream(prompt, image: image, images: images, audio: audio, maxOutputTokens: nil)
  }

  package func stream(
    _ prompt: String, image: Data? = nil, images: [Data] = [], audio: AudioInput? = nil,
    maxOutputTokens: Int?
  ) -> AsyncThrowingStream<String, Error> {
    let conversation = self.conversation
    return AsyncThrowingStream { continuation in
      let task = Task {
        do {
          var requested: Modality = []
          if image != nil || !images.isEmpty { requested.insert(.vision) }
          if audio != nil { requested.insert(.audio) }
          try Self.checkModalities(requested, enabled: modalities)

          var contents: [Content] = [.text(prompt)]
          if let image { contents.append(.imageData(image)) }
          contents.append(contentsOf: images.map { .imageData($0) })
          if let audio { contents.append(audio.content) }
          let message = Message(contents: contents)
          for try await chunk in conversation.sendMessageStream(
            message, maxOutputTokens: maxOutputTokens
          ) {
            let delta = chunk.toString
            if !delta.isEmpty { continuation.yield(delta) }
          }
          continuation.finish()
        } catch {
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { _ in task.cancel() }
    }
  }

  /// Generate a full response (non-streaming convenience).
  public func respond(
    _ prompt: String, image: Data? = nil, images: [Data] = [], audio: AudioInput? = nil
  ) async throws -> String {
    var out = ""
    for try await delta in stream(prompt, image: image, images: images, audio: audio) {
      out += delta
    }
    return out
  }

  /// Stop the answer that is streaming. Does nothing when no answer is streaming, or when it
  /// was already stopped. After it stops an answer, call `reset()` before the next message;
  /// until then, `lastBenchmark()` throws too.
  public func cancel() throws {
    do { try conversation.cancel() } catch LiteRTLMError.conversation(.notAlive) {}
  }

  /// Start a new, empty conversation on the model that is already loaded.
  ///
  /// Use it for a "new chat" button, and after `cancel()`, which ends the conversation. The model
  /// stays in memory, so nothing is loaded again. If an answer is still streaming, it stops and
  /// its stream throws. If `reset()` itself throws, the chat has no conversation: call it again,
  /// or make a new `LiteRTChat`.
  public func reset() async throws {
    let old = conversation
    old.close()
    let next = try await engine.createConversation(with: conversationConfig)
    // Of two resets at once, the first one to get here wins.
    lock.withLock { if current === old { current = next } }
  }

  /// Engine-measured benchmark info for the most recent turn (prefill/decode
  /// tokens-per-second, time-to-first-token). Requires `enableBenchmark: true`
  /// at construction.
  public func lastBenchmark() throws -> BenchmarkInfo { try conversation.getBenchmarkInfo() }

  /// Current resident memory footprint of the app process, in bytes — the
  /// jetsam-relevant `phys_footprint`. Handy for verifying you're under the
  /// device's memory ceiling while a model is loaded.
  public static func memoryFootprintBytes() -> Int64 { processFootprintBytes() }

  // MARK: Model management

  /// Ensure the model file is present locally, downloading it if needed, and
  /// return its absolute path. Useful to pre-download before constructing a chat.
  @discardableResult
  public static func ensureModel(
    _ model: LiteRTModel,
    storageDirectory: URL? = nil,
    onProgress: (@Sendable (ModelDownloader.Progress) -> Void)? = nil
  ) async throws -> String {
    let dir = try storageDirectory ?? defaultStorageDirectory()
    let dest = dir.appendingPathComponent(model.fileName)
    try await ModelDownloader.shared.download(
      from: model.downloadURL, to: dest,
      expectedBytes: model.approximateBytes, onProgress: onProgress)
    return dest.path
  }

  /// The default on-device storage location for models.
  public static func defaultStorageDirectory() throws -> URL {
    let base = try FileManager.default.url(
      for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
    let dir = base.appendingPathComponent("LiteRTModels", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }
}

/// Errors specific to Easy mode.
public enum LiteRTChatError: Error, LocalizedError {
  /// The device does not have enough RAM to load this model safely.
  case insufficientMemory(haveBytes: Int64, needBytes: Int64)
  /// `init(modelFileURL:)` was given a path with no file at it.
  case modelFileNotFound(URL)
  /// The model or chat has no enabled vision tower.
  case unsupportedImageInput
  /// The model or chat has no enabled audio tower.
  case unsupportedAudioInput

  public var errorDescription: String? {
    switch self {
    case .insufficientMemory(let have, let need):
      let haveStr = ByteCountFormatter.string(fromByteCount: have, countStyle: .memory)
      let needStr = ByteCountFormatter.string(fromByteCount: need, countStyle: .memory)
      return
        "This device has \(haveStr) of RAM; this model needs at least \(needStr). "
        + "To try anyway, pass allowUnsafeMemory: true, or leave out minimumDeviceRAM for a local file."
    case .modelFileNotFound(let url):
      return "No model file found at \(url.path)."
    case .unsupportedImageInput:
      return "This chat does not support image input."
    case .unsupportedAudioInput:
      return "This chat does not support audio input."
    }
  }
}
