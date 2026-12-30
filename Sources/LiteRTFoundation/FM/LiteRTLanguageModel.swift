// swift-litert-lm — Foundation Models backend (FM mode)
//
// `LiteRTLanguageModel` makes LiteRT-LM an Apple Foundation Models backend: it
// conforms to the iOS 27 `LanguageModel` protocol, alongside Apple's own
// conformers `SystemLanguageModel` (on-device) and `PrivateCloudComputeLanguageModel`.
//
//   let model   = try await LiteRTLanguageModel(.gemma4_E2B)
//   let session = LanguageModelSession(model: model)          // Apple's exact API
//   let answer  = try await session.respond(to: "Hi")          // streaming / tools / @Generable
//
// The FM API is transcript-based (each turn hands the executor the full
// conversation), while LiteRT-LM is stateful (a `Conversation` accumulates its
// own KV cache). We bridge by rebuilding a fresh LiteRT `Conversation` from the
// transcript on each turn — correct and simple; an incremental fast-path is a
// later optimization.

// Gated on the Xcode 27 toolchain (Swift 6.4), not on `canImport` alone: the
// macOS 26 SDK also ships FoundationModels but without the `LanguageModel`
// protocol, so on Xcode 26 this file must compile to nothing.
#if canImport(FoundationModels) && compiler(>=6.4)

import Foundation
import FoundationModels
import CoreGraphics
import LiteRTLM
import OSLog

private let logger = Logger(
  subsystem: "com.google.odml.litertlm.swift", category: "FoundationModels")

/// A LiteRT-LM model exposed as an Apple Foundation Models backend.
@available(iOS 27.0, macOS 27.0, *)
public struct LiteRTLanguageModel: LanguageModel {
  public typealias Executor = LiteRTExecutor

  public let capabilities: LanguageModelCapabilities
  public let executorConfiguration: LiteRTExecutor.Configuration
  // Observers belong to the caller, outside the shared engine cache.
  fileprivate let observer: ModelObserver
  fileprivate let expectedBytes: Int64?

  /// Create the backend, downloading the model on first use.
  ///
  /// - Parameters:
  ///   - model: Which catalog model to run.
  ///   - storageDirectory: Where to keep the downloaded model (defaults to
  ///     Application Support/LiteRTModels).
  ///   - onDownloadProgress: Called on first run while the model downloads.
  public init(
    _ model: LiteRTModel,
    storageDirectory: URL? = nil,
    onDownloadProgress: (@Sendable (ModelDownloader.Progress) -> Void)? = nil,
    onStage: ModelStageHandler? = nil,
    _: Void = ()  // Swift 5 otherwise matches trailing closures backwards to onStage.
  ) async throws {
    self.observer = ModelObserver(onStage)
    self.expectedBytes = model.approximateBytes
    let path = try await LiteRTChat.ensureModel(
      model, storageDirectory: storageDirectory, onProgress: ModelLoading.progress(onDownloadProgress, onStage))
    self.executorConfiguration = LiteRTExecutor.Configuration(model: model, modelPath: path)
    // Declared capabilities: guided generation and tool calling (both
    // prompt-driven; see the executor) and vision (gates image attachments —
    // the executor rejects an image on a model without it).
    var capabilities: [LanguageModelCapabilities.Capability] = [.guidedGeneration, .toolCalling]
    if model.supportedModalities.contains(.vision) { capabilities.append(.vision) }
    self.capabilities = LanguageModelCapabilities(capabilities)
  }

  /// Create the backend from a **local `.litertlm` file** — no catalog, no
  /// download. For experimenting with your own (e.g. fine-tuned) models through
  /// the Foundation Models API: push the file with `devicectl`, bundle it, or
  /// import it via the Files app, then load it straight by URL.
  ///
  /// - Parameters:
  ///   - modelFileURL: Absolute file URL of an on-disk `.litertlm`.
  ///   - modalities: Towers to enable (default `.all`; only the ones the model
  ///     actually contains will work).
  ///   - visionBackend / audioBackend: Backend per encoder tower (default
  ///     `.cpu()` — the safe choice for Gemma 4-class models).
  ///   - visualTokenBudget: Per-image visual-token cap (nil = engine default).
  ///   - maxTokens: KV/context budget.
  public init(
    modelFileURL url: URL,
    modalities: Modality = .all,
    visionBackend: Backend = .cpu(),
    audioBackend: Backend = .cpu(),
    visualTokenBudget: Int32? = nil,
    maxTokens: Int = 2048,
    onStage: ModelStageHandler? = nil
  ) throws {
    try self.init(
      file: url, modalities: modalities, visionBackend: visionBackend, audioBackend: audioBackend,
      visualTokenBudget: visualTokenBudget, maxTokens: maxTokens,
      observer: ModelObserver(onStage), expectedBytes: nil)
  }

  init(
    file url: URL, modalities: Modality, visionBackend: Backend = .cpu(), audioBackend: Backend = .cpu(),
    visualTokenBudget: Int32? = nil, maxTokens: Int, observer: ModelObserver, expectedBytes: Int64?,
    artifactSHA256: String? = nil
  ) throws {
    self.observer = observer
    self.expectedBytes = expectedBytes
    try ModelLoading.checkFile(url, expectedBytes: expectedBytes)
    var configuration = LiteRTExecutor.Configuration(
      modelPath: url.path,
      visionBackend: modalities.contains(.vision) ? visionBackend : nil,
      audioBackend: modalities.contains(.audio) ? audioBackend : nil,
      visualTokenBudget: visualTokenBudget,
      maxTokens: maxTokens)
    configuration.artifactSHA256 = artifactSHA256
    self.executorConfiguration = configuration
    var capabilities: [LanguageModelCapabilities.Capability] = [.guidedGeneration, .toolCalling]
    if modalities.contains(.vision) { capabilities.append(.vision) }
    self.capabilities = LanguageModelCapabilities(capabilities)
  }

  /// Release every cached LiteRT engine built for FM sessions, freeing their
  /// multi-GB weights. Call when leaving FM mode so a subsequently-loaded engine
  /// (e.g. an Easy-mode `LiteRTChat`) doesn't sit resident alongside it and OOM
  /// the app. Any live `LanguageModelSession` over this backend transparently
  /// rebuilds its engine on the next turn.
  public static func releaseCachedEngines() async {
    await EngineCache.shared.purgeAll()
  }
}

/// Drives generation for `LiteRTLanguageModel` over the FM executor protocol.
@available(iOS 27.0, macOS 27.0, *)
public final class LiteRTExecutor: LanguageModelExecutor {
  public typealias Model = LiteRTLanguageModel

  /// Lightweight description of what engine to build. The actual (async-init)
  /// engine is created lazily by the executor and shared across every executor
  /// whose configuration compares equal, so two sessions over the same file and
  /// the same settings reuse one engine. Carries the engine settings explicitly
  /// so a custom local model works without a catalog `LiteRTModel`.
  public struct Configuration: Hashable, Sendable {
    public let modelPath: String
    fileprivate var artifactSHA256: String?
    let visionBackend: Backend?
    let audioBackend: Backend?
    let visualTokenBudget: Int32?
    let maxTokens: Int

    /// Settings derived from a catalog model.
    init(model: LiteRTModel, modelPath: String) {
      self.modelPath = modelPath
      self.visionBackend = model.supportedModalities.contains(.vision) ? model.visionBackend : nil
      self.audioBackend = model.supportedModalities.contains(.audio) ? model.audioBackend : nil
      self.visualTokenBudget = model.defaultVisualTokenBudget
      self.maxTokens = model.defaultMaxTokens
    }

    /// Explicit settings for a custom / local model.
    public init(
      modelPath: String, visionBackend: Backend?, audioBackend: Backend?,
      visualTokenBudget: Int32?, maxTokens: Int
    ) {
      self.modelPath = modelPath
      self.visionBackend = visionBackend
      self.audioBackend = audioBackend
      self.visualTokenBudget = visualTokenBudget
      self.maxTokens = maxTokens
    }

    // Equality covers every field: two models over the same file but different
    // vision/audio backends (or token budgets) genuinely need different engines,
    // and must not collide in `EngineCache`.
  }

  private let engine: LazyEngine
  private let visualTokenBudget: Int32?

  public init(configuration: Configuration) throws {
    // Share one engine per configuration across executors. FM may build a new
    // executor per session (e.g. a session created with tools), and each engine
    // loads multi-GB weights — without sharing, a second session OOMs the app.
    self.engine = EngineCache.shared.engine(for: configuration)
    self.visualTokenBudget = configuration.visualTokenBudget
  }

  public func prewarm(model: Model, transcript: Transcript) {
    // Kick off engine creation + a tiny warmup so the first real turn is fast.
    Task { try? await engine.prewarmed(model: model) }
  }

  public func respond(
    to request: LanguageModelExecutorGenerationRequest,
    model: Model,
    streamingInto channel: LanguageModelExecutorGenerationChannel
  ) async throws {
    try Self.checkCapabilities(of: model, for: request)
    let engine = try await self.engine.ready(model: model)
    // Guided generation (G2): if the request carries a schema, encode it to JSON
    // and steer the model toward it via the prompt (skeleton-in-prompt). Tools: if
    // the request enables tools, describe them in the prompt and detect a
    // tool-call in the output. Both are soft (prompt-driven); hard constrained
    // decoding (llguidance) is a follow-up.
    let tools = request.enabledToolDefinitions
    let schemaJSON = request.schema.flatMap { try? Self.encodeSchema($0) }
    let plan = try Self.plan(from: request.transcript, schemaJSON: schemaJSON, tools: tools)

    // Lower temperature for guided / tool generation (more reliable JSON).
    let structured = schemaJSON != nil || !tools.isEmpty
    let temperature: Float = structured ? 0.0 : 0.8
    let conversation = try await engine.createConversation(
      with: ConversationConfig(
        systemMessage: plan.systemMessage,
        initialMessages: plan.history,
        samplerConfig: try? SamplerConfig(topK: 40, topP: 0.95, temperature: temperature),
        visualTokenBudget: visualTokenBudget))
    // Release this request's native conversation when the request ends.
    defer { conversation.close() }

    if !tools.isEmpty {
      // Tool mode: buffer the output; if it's a tool call, emit a ToolCalls event
      // (FM executes the session's tool and re-invokes us with the result);
      // otherwise emit the answer as text.
      var full = ""
      for try await chunk in conversation.sendMessageStream(plan.prompt) { full += chunk.toString }
      if let call = Self.parseToolCall(from: full, tools: tools) {
        await channel.send(
          .toolCalls(
            action: .toolCall(
              id: UUID().uuidString, name: call.name,
              action: .appendArguments(call.arguments, tokenCount: call.arguments.count))))
      } else {
        await channel.send(.response(action: .appendText(full, tokenCount: full.count)))
      }
    } else if schemaJSON != nil {
      // Guided: accumulate, extract the JSON object (models wrap it in
      // prose/fences), and emit once so FM parses the @Generable type cleanly.
      var full = ""
      for try await chunk in conversation.sendMessageStream(plan.prompt) { full += chunk.toString }
      let json = Self.unwrapSchemaEcho(
        Self.extractJSONObject(from: full) ?? full, schemaJSON: schemaJSON)
      if let field = Self.schemaEchoField(in: json, schemaJSON: schemaJSON) {
        throw LiteRTFMError.schemaEcho(field: field)
      }
      await channel.send(.response(action: .appendText(json, tokenCount: json.count)))
    } else {
      for try await chunk in conversation.sendMessageStream(plan.prompt) {
        let delta = chunk.toString
        if !delta.isEmpty {
          await channel.send(.response(action: .appendText(delta, tokenCount: 1)))
        }
      }
    }
  }

  /// Refuse, loudly, what the model did not declare: an image attachment on a
  /// model created without a vision backend is `unsupportedCapability(.vision)`,
  /// never a silently dropped segment.
  private static func checkCapabilities(
    of model: Model, for request: LanguageModelExecutorGenerationRequest
  ) throws {
    if !model.capabilities.contains(.vision), hasImageAttachment(request.transcript) {
      throw LanguageModelError.unsupportedCapability(
        .init(
          capability: .vision,
          debugDescription: "This model does not support image attachments."))
    }
  }

  private static func hasImageAttachment(_ transcript: Transcript) -> Bool {
    transcript.contains { entry in
      let segments: [Transcript.Segment]
      switch entry {
      case .instructions(let i): segments = i.segments
      case .prompt(let p): segments = p.segments
      case .response(let r): segments = r.segments
      case .toolOutput(let o): segments = o.segments
      default: return false
      }
      return segments.contains { segment in
        if case .attachment(let a) = segment, case .image = a.content { return true }
        return false
      }
    }
  }

  /// Undo a "schema echo": asked for an object matching a schema, a small model
  /// sometimes returns the schema itself with the values filled in under
  /// `properties` (`{"type": "object", "properties": {"colors": [...]}, ...}`).
  /// When the object carries none of the schema's top-level keys but its
  /// `properties` member does, hand FM that member instead.
  private static func unwrapSchemaEcho(_ json: String, schemaJSON: String?) -> String {
    guard let schemaJSON,
      let schemaData = schemaJSON.data(using: .utf8),
      let schema = (try? JSONSerialization.jsonObject(with: schemaData)) as? [String: Any],
      let expected = (schema["properties"] as? [String: Any])?.keys, !expected.isEmpty,
      let data = json.data(using: .utf8),
      let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
      !expected.contains(where: { obj[$0] != nil }),
      let inner = obj["properties"] as? [String: Any],
      expected.contains(where: { inner[$0] != nil }),
      let out = try? JSONSerialization.data(withJSONObject: inner),
      let string = String(data: out, encoding: .utf8)
    else { return json }
    logger.warning("Guided generation: unwrapped a schema-shaped reply to its `properties`.")
    return string
  }

  /// Guided-generation guidance for the prompt: a field guide (name, type,
  /// description) plus a skeleton instance with `<...>` placeholders, both built
  /// from the encoded `GenerationSchema`. The raw schema never enters the
  /// prompt: a small model imitates whatever shape it sees, and a schema dump
  /// comes back as the schema (`{"colors": {"type": "array", "items": ...}}`),
  /// which no post-processing can turn into the array that was asked for.
  static func guidedInstructions(fromSchemaJSON json: String) -> String {
    guard let data = json.data(using: .utf8),
      let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    else {
      return "Respond with ONLY a JSON object that conforms to this JSON schema. "
        + "Output valid JSON and nothing else:\n\(json)"
    }
    let hint = SchemaHint(definitions: root["$defs"] as? [String: Any] ?? [:])
    var guide: [String] = []
    hint.describe(root, path: "", into: &guide, depth: 0)
    var lines = [
      "Respond with ONLY a JSON object and nothing else: no prose, no code fence, "
        + "and do not repeat these instructions."
    ]
    if !guide.isEmpty {
      lines.append("Fields:")
      lines.append(contentsOf: guide)
    }
    lines.append("Use exactly this shape, replacing every <...> placeholder with a real value:")
    lines.append(hint.skeleton(root, depth: 0))
    return lines.joined(separator: "\n")
  }

  /// A nested schema echo that no unwrapping can repair: a top-level field whose
  /// value is a schema node (`{"type": "array", "items": ...}`) where the schema
  /// asks for a non-object. Returns the offending field so the caller can fail
  /// loudly instead of handing FM a value it cannot decode.
  static func schemaEchoField(in json: String, schemaJSON: String?) -> String? {
    guard let schemaJSON,
      let schemaData = schemaJSON.data(using: .utf8),
      let schema = (try? JSONSerialization.jsonObject(with: schemaData)) as? [String: Any],
      let properties = schema["properties"] as? [String: Any],
      let data = json.data(using: .utf8),
      let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    else { return nil }
    let hint = SchemaHint(definitions: schema["$defs"] as? [String: Any] ?? [:])
    for key in properties.keys.sorted() {
      guard let expected = (properties[key] as? [String: Any]).map(hint.resolve),
        let expectedType = expected["type"] as? String, expectedType != "object",
        let value = object[key] as? [String: Any],
        (value["type"] as? String) == expectedType
      else { continue }
      return key
    }
    return nil
  }

  /// Walks an encoded `GenerationSchema` (JSON Schema with `$defs` / `$ref`,
  /// `x-order`, `enum`, `anyOf`, `required`) to render the field guide and the
  /// placeholder instance used by `guidedInstructions`.
  struct SchemaHint {
    let definitions: [String: Any]
    private static let maxDepth = 6

    func resolve(_ node: [String: Any]) -> [String: Any] {
      if let ref = node["$ref"] as? String, let name = ref.split(separator: "/").last,
        let target = definitions[String(name)] as? [String: Any]
      {
        return target
      }
      if let anyOf = node["anyOf"] as? [[String: Any]], let first = anyOf.first {
        return resolve(first)
      }
      return node
    }

    /// Properties in `x-order` (declaration order), then any the order missed.
    func orderedProperties(_ node: [String: Any]) -> [(String, [String: Any])] {
      guard let properties = node["properties"] as? [String: Any] else { return [] }
      let declared = (node["x-order"] as? [String]) ?? []
      let keys = declared.filter { properties[$0] != nil }
        + properties.keys.sorted().filter { !declared.contains($0) }
      return keys.compactMap { key in (properties[key] as? [String: Any]).map { (key, $0) } }
    }

    func skeleton(_ raw: [String: Any], depth: Int) -> String {
      guard depth < Self.maxDepth else { return "<value>" }
      let node = resolve(raw)
      if let values = node["enum"] as? [Any] {
        return "\"<" + values.map { "\($0)" }.joined(separator: " | ") + ">\""
      }
      switch node["type"] as? String {
      case "object":
        let fields = orderedProperties(node).map { key, child in
          "\"\(key)\": \(skeleton(child, depth: depth + 1))"
        }
        return "{" + fields.joined(separator: ", ") + "}"
      case "array":
        let item = (node["items"] as? [String: Any]).map { skeleton($0, depth: depth + 1) }
        return "[\(item ?? "<value>")]"
      case "string": return "\"<string>\""
      case "integer": return "<integer>"
      case "number": return "<number>"
      case "boolean": return "<true or false>"
      default: return "<value>"
      }
    }

    func describe(_ raw: [String: Any], path: String, into lines: inout [String], depth: Int) {
      guard depth < Self.maxDepth else { return }
      let node = resolve(raw)
      let required = Set(node["required"] as? [String] ?? [])
      for (key, rawChild) in orderedProperties(node) {
        let child = resolve(rawChild)
        let name = path.isEmpty ? key : "\(path).\(key)"
        var parts = [typeName(child)]
        if !required.contains(key) { parts.append("optional") }
        var line = "- \(name) (\(parts.joined(separator: ", ")))"
        if let description = (rawChild["description"] ?? child["description"]) as? String,
          !description.isEmpty
        {
          line += ": \(description)"
        }
        lines.append(line)
        switch child["type"] as? String {
        case "object":
          describe(child, path: name, into: &lines, depth: depth + 1)
        case "array":
          if let items = child["items"] as? [String: Any],
            (resolve(items)["type"] as? String) == "object"
          {
            describe(items, path: name + "[]", into: &lines, depth: depth + 1)
          }
        default: break
        }
      }
    }

    func typeName(_ node: [String: Any]) -> String {
      if let values = node["enum"] as? [Any] {
        return "one of " + values.map { "\"\($0)\"" }.joined(separator: ", ")
      }
      switch node["type"] as? String {
      case "array":
        let item = (node["items"] as? [String: Any]).map { typeName(resolve($0)) }
        return "array of \(item ?? "value")"
      case let other?: return other
      default: return "value"
      }
    }
  }

  /// Extract the first balanced JSON object from model text (strips prose/fences).
  private static func extractJSONObject(from text: String) -> String? {
    guard let start = text.firstIndex(of: "{") else { return nil }
    var depth = 0
    var inString = false
    var escaped = false
    var idx = start
    while idx < text.endIndex {
      let ch = text[idx]
      if inString {
        if escaped { escaped = false } else if ch == "\\" { escaped = true }
        else if ch == "\"" { inString = false }
      } else if ch == "\"" {
        inString = true
      } else if ch == "{" {
        depth += 1
      } else if ch == "}" {
        depth -= 1
        if depth == 0 { return String(text[start...idx]) }
      }
      idx = text.index(after: idx)
    }
    return nil
  }

  // MARK: Transcript → LiteRT messages

  private struct Plan {
    let systemMessage: Message?
    let history: [Message]
    let prompt: Message
  }

  /// Split the FM transcript into a system message, prior turns (history), and
  /// the message to generate from. The generation trigger is the last `.prompt`
  /// OR (in a tool round-trip) the last `.toolOutput`. Schema/tool guidance is
  /// added as appropriate.
  private static func plan(
    from transcript: Transcript, schemaJSON: String?, tools: [Transcript.ToolDefinition]
  ) throws -> Plan {
    let entries = Array(transcript)
    guard
      let triggerIndex = entries.lastIndex(where: {
        switch $0 {
        case .prompt, .toolOutput: return true
        default: return false
        }
      })
    else {
      throw LiteRTFMError.noPrompt
    }

    var systemText: [String] = []
    if !tools.isEmpty { systemText.append(toolInstructions(tools)) }
    var history: [Message] = []
    var trigger: Message?

    for (i, entry) in entries.enumerated() {
      let isTrigger = (i == triggerIndex)
      switch entry {
      case .instructions(let instructions):
        systemText.append(text(of: instructions.segments))
      case .prompt(let p):
        var c = contents(of: p.segments)
        if isTrigger, let schemaJSON, !schemaJSON.isEmpty {
          c.append(.text("\n\n" + guidedInstructions(fromSchemaJSON: schemaJSON)))
        }
        let message = Message(contents: c, role: .user)
        if isTrigger { trigger = message } else { history.append(message) }
      case .response(let r):
        history.append(Message(contents: [.text(text(of: r.segments))], role: .model))
      case .toolOutput(let output):
        let result = text(of: output.segments)
        // Keep the chain open: a bare "answer the user" here makes the model
        // stop after one call even when the request needs several tools.
        let message = Message(
          "Tool \"\(output.toolName)\" returned: \(result)\n"
            + "If more tool calls are needed to finish the user's request, call the "
            + "next tool; otherwise answer the user using the results.",
          role: .user)
        if isTrigger { trigger = message } else { history.append(message) }
      case .toolCalls(let toolCalls):
        // Render past calls the way the model is asked to make them. A literal
        // "[the assistant called a tool]" placeholder here gets parroted back
        // as the next answer at temperature 0, killing multi-step chains.
        let rendered = toolCalls
          .map { "{\"tool_call\": {\"name\": \"\($0.toolName)\"}}" }
          .joined(separator: "\n")
        history.append(Message(rendered, role: .model))
      case .reasoning:
        break
      @unknown default:
        break
      }
    }

    let system = systemText.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    return Plan(
      systemMessage: system.isEmpty ? nil : Message(system, role: .system),
      history: history,
      prompt: trigger!  // guaranteed by triggerIndex
    )
  }

  /// Describe the enabled tools and the tool-call JSON format for the prompt.
  /// Arguments are shown as a minimal example object, NOT the raw
  /// GenerationSchema JSON — small models imitate whatever shape they see, and
  /// a schema dump gets echoed back as nested schema-shaped "arguments".
  private static func toolInstructions(_ tools: [Transcript.ToolDefinition]) -> String {
    var lines = ["You can call tools to help answer the user. Available tools:"]
    for tool in tools {
      let schemaJSON = (try? encodeSchema(tool.parameters)) ?? "{}"
      let hint = argumentsHint(fromSchemaJSON: schemaJSON) ?? schemaJSON
      lines.append("- \(tool.name): \(tool.description). Call it with arguments like: \(hint)")
    }
    lines.append(
      "To call a tool, reply with ONLY this JSON and nothing else: "
        + "{\"tool_call\": {\"name\": \"<tool name>\", \"arguments\": { ... }}}. "
        + "If no tool is needed, answer the user directly.")
    lines.append(
      "Call at most one tool per reply. Never ask the user a follow-up question — "
        + "if a detail is missing, choose a sensible value yourself.")
    return lines.joined(separator: "\n")
  }

  /// Parse a tool call from model output, if present and naming a known tool.
  /// Accepts the instructed JSON shape and, as a fallback, Gemma's native
  /// function-calling syntax (`<|tool_call>call:name{arg: "value"}<tool_call|>`),
  /// which fine-tuned checkpoints sometimes revert to despite the instructions.
  private static func parseToolCall(from text: String, tools: [Transcript.ToolDefinition])
    -> (name: String, arguments: String)?
  {
    // The model may batch several {"tool_call": …} objects (one per line)
    // despite being asked for one per reply — parse the FIRST parseable one;
    // FM feeds the result back and the model re-issues the rest next round.
    var candidates = [text]
    if text.contains("\n") {
      candidates = text.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        + candidates
    }
    for candidate in candidates {
      if let hit = parseSingleToolCall(from: candidate, tools: tools) { return hit }
    }
    return parseNativeToolCall(from: text, tools: tools)
  }

  /// Rewrite object keys to proper quoted form, whether the model wrote them
  /// bare ({area: …}), half-quoted ({area": …} — an ODD quote count that also
  /// derails the string-aware brace scanners), or fully quoted. Run BEFORE
  /// any structural extraction.
  private static func quotedKeys(_ text: String) -> String {
    text.replacingOccurrences(
      of: #"([{,]\s*)"?([A-Za-z_][A-Za-z0-9_]*)"?(\s*:)"#,
      with: "$1\"$2\"$3",
      options: .regularExpression)
  }

  /// The instructed JSON shape, from one candidate chunk (with brace repair).
  private static func parseSingleToolCall(from rawText: String, tools: [Transcript.ToolDefinition])
    -> (name: String, arguments: String)?
  {
    let text = quotedKeys(rawText)
    guard let json = extractJSONObject(from: text) ?? repairedJSONObject(from: text),
      let data = json.data(using: .utf8),
      let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
      let call = obj["tool_call"] as? [String: Any],
      let name = call["name"] as? String,
      tools.contains(where: { $0.name == name })
    else { return nil }
    let args = call["arguments"] ?? [String: Any]()
    let argsData = (try? JSONSerialization.data(withJSONObject: args)) ?? Data("{}".utf8)
    let raw = String(data: argsData, encoding: .utf8) ?? "{}"
    return (name, normalizedArguments(from: raw))
  }

  /// Gemma-native fallback: `call:<name>` followed by a balanced `{…}` argument
  /// object. Bare identifier keys are quoted so `{text: "hi"}` parses as JSON.
  private static func parseNativeToolCall(from text: String, tools: [Transcript.ToolDefinition])
    -> (name: String, arguments: String)?
  {
    guard let marker = text.range(of: "call:") else { return nil }
    let after = quotedKeys(String(text[marker.upperBound...]))
    let name = String(after.prefix(while: { $0.isLetter || $0.isNumber || $0 == "_" }))
    guard tools.contains(where: { $0.name == name }) else { return nil }
    guard let argsRaw = extractJSONObject(from: after) ?? repairedJSONObject(from: after) else {
      return (name, "{}")
    }
    return (name, normalizedArguments(from: argsRaw))
  }

  /// Build a minimal example arguments object (`{"city": "<value>"}`) from an
  /// encoded GenerationSchema, for the tool instructions.
  private static func argumentsHint(fromSchemaJSON json: String) -> String? {
    guard let data = json.data(using: .utf8),
      let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
      let properties = obj["properties"] as? [String: Any]
    else { return nil }
    if properties.isEmpty { return "{}" }
    let fields = properties.keys.sorted().map { "\"\($0)\": \"<value>\"" }
    return "{" + fields.joined(separator: ", ") + "}"
  }

  /// Salvage an argument object whose closing brace(s) were cut off: take the
  /// first `{` through the LAST `}` present and append the closers the
  /// string-aware depth scan says are missing.
  private static func repairedJSONObject(from text: String) -> String? {
    guard let start = text.firstIndex(of: "{"),
      let lastBrace = text.lastIndex(of: "}"),
      lastBrace > start
    else { return nil }
    let end = text.index(after: lastBrace)
    var depth = 0
    var inString = false
    var escaped = false
    var idx = start
    while idx < end {
      let ch = text[idx]
      if inString {
        if escaped { escaped = false } else if ch == "\\" { escaped = true }
        else if ch == "\"" { inString = false }
      } else if ch == "\"" {
        inString = true
      } else if ch == "{" {
        depth += 1
      } else if ch == "}" {
        depth -= 1
      }
      idx = text.index(after: idx)
    }
    guard depth >= 0 else { return nil }
    return String(text[start..<end]) + String(repeating: "}", count: depth)
  }

  /// Best-effort cleanup of model-written arguments: quote bare identifier
  /// keys (`{text: "hi"}`), then unwrap a "schema echo" — a field whose value
  /// is an object nesting the same field (`{"message": {"message": "hi",
  /// "x-order": …}}`), which small models produce by imitating the schema.
  private static func normalizedArguments(from raw: String) -> String {
    for candidate in [raw, quotedKeys(raw)] {
      guard let data = candidate.data(using: .utf8),
        var obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
      else { continue }
      for (key, value) in obj {
        if let inner = value as? [String: Any], let unwrapped = inner[key] {
          obj[key] = unwrapped
        }
      }
      if let out = try? JSONSerialization.data(withJSONObject: obj),
        let string = String(data: out, encoding: .utf8) {
        return string
      }
    }
    return "{}"
  }

  /// Concatenate the text of a segment list (non-text segments ignored for now).
  private static func text(of segments: [Transcript.Segment]) -> String {
    segments.compactMap { segment in
      if case .text(let t) = segment { return t.content } else { return nil }
    }.joined(separator: " ")
  }

  /// Encode an FM `GenerationSchema` to a JSON Schema string (it's `Codable`).
  private static func encodeSchema(_ schema: GenerationSchema) throws -> String {
    let data = try JSONEncoder().encode(schema)
    return String(data: data, encoding: .utf8) ?? ""
  }

  /// Map FM segments to LiteRT content: text and image attachments. (Audio and
  /// video have no FM transcript segment since Xcode 27 beta 5 dropped
  /// `Transcript.CustomSegment`; use Easy mode's `LiteRTChat` for those.)
  private static func contents(of segments: [Transcript.Segment]) -> [Content] {
    var out: [Content] = []
    for segment in segments {
      switch segment {
      case .text(let t):
        if !t.content.isEmpty { out.append(.text(t.content)) }
      case .attachment(let attachment):
        if case .image(let image) = attachment.content {
          if let png = pngData(from: image.cgImage) {
            out.append(.imageData(png))
          } else {
            // Don't fail the turn, but leave a trace: a silently missing image
            // makes the model's answer look wrong for no visible reason.
            logger.warning("Dropping an image attachment: PNG encoding failed.")
          }
        }
      case .structure:
        break  // structured (guided-generation) content — a later phase
      @unknown default:
        break
      }
    }
    return out.isEmpty ? [.text("")] : out
  }
}

/// Errors specific to the Foundation Models bridge.
@available(iOS 27.0, macOS 27.0, *)
public enum LiteRTFMError: Error, LocalizedError {
  case noPrompt
  /// Guided generation: the model returned the schema of `field` instead of a
  /// value for it, and the reply cannot be decoded into the requested type.
  case schemaEcho(field: String)

  public var errorDescription: String? {
    switch self {
    case .noPrompt: return "The transcript contains no prompt to respond to."
    case .schemaEcho(let field):
      return "Guided generation failed: the model returned the schema for \"\(field)\" "
        + "instead of a value."
    }
  }
}

/// Process-wide cache of one `LazyEngine` per configuration, so multiple FM
/// executors / sessions sharing a configuration share a single loaded engine.
@available(iOS 27.0, macOS 27.0, *)
private final class EngineCache: @unchecked Sendable {
  static let shared = EngineCache()
  private let lock = NSLock()
  private var engines: [LiteRTExecutor.Configuration: LazyEngine] = [:]

  func engine(for configuration: LiteRTExecutor.Configuration) -> LazyEngine {
    lock.lock()
    defer { lock.unlock() }
    if let engine = engines[configuration] { return engine }
    let engine = LazyEngine(configuration: configuration)
    engines[configuration] = engine
    return engine
  }

  /// Free the weights of every engine. The entries stay, so a purge also finds an engine that an open session
  /// built again after the last one.
  func purgeAll() async {
    for engine in all() { await engine.release() }
  }

  private func all() -> [LazyEngine] { lock.withLock { Array(engines.values) } }
}

/// Lazily creates and caches the LiteRT engine. The FM executor's `init` is
/// synchronous but engine initialization is async, so we defer it to the first
/// `respond` (which is async) and memoize the result.
@available(iOS 27.0, macOS 27.0, *)
private actor LazyEngine {
  private let configuration: LiteRTExecutor.Configuration
  private var load: (stages: LoadStages, task: Task<Engine, Error>)?
  private var warmed = false

  init(configuration: LiteRTExecutor.Configuration) {
    self.configuration = configuration
  }

  func ready(model: LiteRTLanguageModel) async throws -> Engine {
    // A purged session can load again after its initial reservation has ended.
    let use = ModelUse()
    defer { withExtendedLifetime(use) {} }
    let file = URL(fileURLWithPath: configuration.modelPath)
    let current = load ?? (stages: LoadStages(ModelLoading.stage(for: file)), task: start())
    load = current
    current.stages.join(model.observer)
    defer { model.observer.handoff() }
    do {
      let engine = try await current.task.value
      current.stages.finish()
      return engine
    } catch {
      if load?.task == current.task { load = nil }
      throw ModelLoading.failure(file: file, expectedBytes: model.expectedBytes, underlying: error)
    }
  }

  private func start() -> Task<Engine, Error> {
    let configuration = self.configuration
    return Task {
      // Bring up the towers the configuration names: vision, so image attachments work through
      // the FM API, and audio. Backends come from the configuration
      // (Gemma 4 E2B: both CPU — vision Metal fails STABLEHLO_COMPOSITE, audio is
      // CPU-only). The visual-token budget is applied per conversation in
      // `respond`, so no process-global flags are touched here.
      let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
      let config = try EngineConfig(
        modelPath: configuration.modelPath, backend: .gpu,
        visionBackend: configuration.visionBackend,
        audioBackend: configuration.audioBackend,
        maxNumTokens: configuration.maxTokens, cacheDir: caches?.path,
        // Reserve multiple vision slots when the runtime uses the legacy image limit.
        maxNumImages: configuration.visionBackend != nil ? 16 : nil)
      let created = Engine(engineConfig: config)
      try await created.initialize()
      return created
    }
  }

  func prewarmed(model: LiteRTLanguageModel) async throws {
    let engine = try await ready(model: model)
    if warmed { return }
    warmed = true
    let warmup = try await engine.createConversation()
    defer { warmup.close() }
    for try await _ in warmup.sendMessageStream(Message("Hi")) {}
  }

  /// Tear down the loaded engine, freeing its weights. A later `ready()`
  /// rebuilds it from scratch.
  func release() {
    load = nil
    warmed = false
  }
}

#endif
