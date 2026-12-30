import Foundation
#if canImport(LiteRTFoundation)
import LiteRTFoundation
#endif
#if canImport(LiteRTLM)
import LiteRTLM
#endif

// The native model retains its source until after lrtg_model_close.
struct GraphFile {
  #if canImport(LiteRTLM)
  private let use = ModelUse()
  #endif
  let url: URL

  func compile<Model>(_ open: (GraphFile) throws -> Model) throws -> Model {
    try Task.checkCancellation()
    let model = try open(self)
    try Task.checkCancellation()
    return model
  }

  static func locations(repository: String, file: String, revision: String, support: URL) throws
    -> (remote: URL, local: URL) {
    let parts = repository.components(separatedBy: "/")
    let paths = parts + [revision] + file.components(separatedBy: "/")
    guard parts.count == 2, !revision.contains("/"),
          paths.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && !$0.contains("\0") }) else {
      throw TFLiteError("Expected owner/repository, a revision and a relative file path")
    }
    let remote = URL(string: "https://huggingface.co")!.appendingPathComponent(repository)
      .appendingPathComponent("resolve").appendingPathComponent(revision).appendingPathComponent(file)
    let local = support.appendingPathComponent("LiteRTModels", isDirectory: true)
      .appendingPathComponent(repository, isDirectory: true).appendingPathComponent(file, isDirectory: false)
    return (remote, local)
  }
}

public actor TFLiteModel {
  public enum Precision: Int32, Sendable, Codable {
    case float16 = 1, float16WithFloat32Sums = 3, float32 = 2
  }

  public enum Compute: Sendable, Equatable, Codable {
    case gpu(Precision)
    case cpu(threads: Int32)

    var precision: Int32 {
      if case .gpu(let precision) = self { return precision.rawValue }
      return 0
    }

    var halfPrecision: Bool {
      if case .gpu(let precision) = self { return precision != .float32 }
      return false
    }

    var threads: Int32 {
      if case .cpu(let threads) = self { return threads }
      return 1
    }
  }

  /// Where LiteRT placed the operations across the compiled model.
  public enum Placement: Sendable {
    case cpu, gpu, mixed

    init(gpuNodes: Int32, total: Int32) {
      self = gpuNodes == 0 ? .cpu : gpuNodes == total ? .gpu : .mixed
    }
  }

  public nonisolated let signatures: [Signature]
  public nonisolated let placement: Placement
  private let invoke: (Signature, [String: Tensor]) throws -> [String: Tensor]
  // Until the first answer has been looked at.
  private var unproven: Bool

  init(signatures: [Signature], placement: Placement, halfPrecision: Bool = false,
       invoke: @escaping (Signature, [String: Tensor]) throws -> [String: Tensor]) {
    self.signatures = signatures
    self.placement = placement
    self.invoke = invoke
    unproven = halfPrecision
  }

  #if canImport(CLiteRTGraph)
  public init(contentsOf url: URL, compute: Compute = .gpu(.float16)) async throws {
    guard url.isFileURL else { throw TFLiteError("Expected a file URL, got \(url)") }
    guard compute.threads > 0 else { throw TFLiteError("CPU thread count must be positive") }
    try self.init(file: GraphFile(url: url), compute: compute)
  }

  private init(file: GraphFile, compute: Compute) throws {
    let graph = try NativeGraph(file, compute: compute)
    signatures = graph.signatures.map(\.info)
    placement = try graph.placement(compute)
    unproven = compute.halfPrecision && placement != .cpu
    try Task.checkCancellation()
    invoke = { signature, inputs in
      let native = try graph.open(key: signature.name)
      return try native.invoke(inputs)
    }
  }

  #if canImport(LiteRTFoundation)
  /// Progress is the fraction downloaded, including 1 for an already cached file.
  public init(repository: String, file: String, revision: String = "main",
              compute: Compute = .gpu(.float16), onProgress: (@Sendable (Double) -> Void)? = nil) async throws {
    guard compute.threads > 0 else { throw TFLiteError("CPU thread count must be positive") }
    try Task.checkCancellation()
    let support = try FileManager.default.url(
      for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
    let paths = try GraphFile.locations(repository: repository, file: file, revision: revision, support: support)
    let source = GraphFile(url: paths.local)
    onProgress?(0)
    try await ModelDownloader.shared.download(from: paths.remote, to: source.url) { onProgress?($0.fraction) }
    onProgress?(1)
    try self.init(file: source, compute: compute)
  }
  #endif
  #endif

  /// With no name, exactly one signature must match all input names, shapes and element types.
  public func run(_ inputs: [String: Tensor], signature name: String? = nil) throws -> [String: Tensor] {
    try Task.checkCancellation()
    let selected = try Signature.select(signatures, named: name, inputs: inputs)
    let outputs = try invoke(selected, inputs)
    if unproven {
      // Large sums leave the range of 16 bits, and LiteRT reports no error.
      guard try !outputs.values.contains(where: { try $0.containsNaN }) else {
        throw TFLiteError("The GPU answered with NaN in half precision. Load the model with "
          + "compute: .gpu(.float32), or let TFLiteModel.checked choose the setting")
      }
      unproven = false
    }
    try Task.checkCancellation()
    return outputs
  }
}

private extension Tensor {
  var containsNaN: Bool {
    get throws { try (type == .float32 || type == .float16) && floats.contains(where: \.isNaN) }
  }
}
