import Foundation
#if canImport(CLiteRTGraph)
import CLiteRTGraph

private let statuses: [Int32: String] = [
  1: "invalid argument", 2: "memory allocation failed", 3: "runtime failure", 4: "missing input tensor",
  5: "unsupported operation", 6: "resource not found", 7: "timeout", 8: "wrong version",
  9: "unknown error", 10: "already exists", 11: "precondition failed", 100: "cancelled",
  500: "file I/O error", 501: "invalid FlatBuffer", 502: "dynamic loading failed",
  503: "serialization failed", 504: "compilation failed", 1000: "index out of bounds",
  1001: "invalid graph type", 1002: "invalid graph", 1003: "graph modification failed",
  1500: "invalid tool configuration", 2000: "no matching operator conversion", 2001: "invalid operator conversion",
  3000: "no matching pattern", 3001: "invalid transformation", 4000: "unsupported runtime version",
  4001: "unsupported compiler version", 4002: "incompatible bytecode version",
  5000: "unsupported shape inference", 5001: "shape inference failed"
]

private func check(_ result: lrtg_result, _ context: String) throws {
  if result.code != 0 {
    let port = result.port.map { " port '\(String(cString: $0))'" } ?? ""
    let status = statuses[result.code] ?? "unknown LiteRT status"
    let hint = result.code == 501 ? " Check that the file is a complete .tflite model." : ""
    throw TFLiteError("\(context)\(port): \(String(cString: result.message)), \(status) (\(result.code)).\(hint)")
  }
}

private final class Environment {
  let handle: OpaquePointer

  init(file: String) throws {
    var pointer: OpaquePointer?
    try check(lrtg_environment_open(&pointer), file)
    guard let pointer else { throw TFLiteError("LiteRT returned no environment for \(file)") }
    handle = pointer
  }

  deinit { lrtg_environment_close(handle) }
}

private final class ModelGraph {
  let source: GraphFile
  let environment: Environment
  private(set) var failed = false
  let file: String
  let handle: OpaquePointer

  init(_ source: GraphFile, environment: Environment, compute: TFLiteModel.Compute) throws {
    self.source = source
    let url = source.url
    self.environment = environment
    file = url.lastPathComponent
    var pointer: OpaquePointer?
    try check(lrtg_model_open(environment.handle, url.path, compute.precision, compute.threads, &pointer), file)
    guard let pointer else { throw TFLiteError("LiteRT returned no model for \(file)") }
    handle = pointer
  }

  func checkExecution(_ result: lrtg_result, _ context: @autoclosure () -> String) throws {
    guard result.code != 0 else { return }
    failed = true
    try check(result, context())
  }

  deinit { lrtg_model_close(handle) }
}

package final class NativeSignature {
  private let model: ModelGraph
  private let handle: OpaquePointer
  private let context: String
  private var prepared = false
  private var written = Set<Int>()
  let info: TFLiteModel.Signature

  fileprivate init(model: ModelGraph, index: Int) throws {
    self.model = model
    var pointer: OpaquePointer?
    var key: UnsafePointer<CChar>?
    try check(lrtg_signature_describe(model.handle, index, &key, &pointer), model.file)
    guard let pointer else { throw TFLiteError("Missing signature \(index) in \(model.file)") }
    handle = pointer
    let name = key.map { String(cString: $0) } ?? ""
    context = "\(model.file) (\(name))"
    do {
      info = try TFLiteModel.Signature(
        name: name, inputs: Self.tensors(pointer, true, context), outputs: Self.tensors(pointer, false, context))
    } catch {
      lrtg_signature_close(pointer)
      throw error
    }
  }

  deinit { lrtg_signature_close(handle) }

  private static func tensors(_ handle: OpaquePointer, _ input: Bool, _ context: String) throws -> [TFLiteModel.Port] {
    var count = 0
    try check(lrtg_tensor_count(handle, input, &count), context)
    return try (0..<count).map { index in
      var item = lrtg_tensor()
      try check(lrtg_tensor_info(handle, input, index, &item), context)
      guard let key = item.name else { throw TFLiteError("Unnamed tensor in \(context)") }
      let name = String(cString: key)
      let shape = UnsafeBufferPointer(start: item.dimensions, count: item.rank).map { max(-1, Int($0)) }
      var port = TFLiteModel.Port(name: name, shape: shape, typeName: String(cString: item.type_name))
      if item.per_tensor { port.quantization = .init(scale: item.scale, zeroPoint: item.zero_point) }
      port.isPerChannelQuantized = item.per_channel
      return port
    }
  }

  fileprivate func prepare() throws {
    guard !prepared else { return }
    // Reject the whole signature before allocating even its first buffer.
    try info.validate()
    for (input, ports) in [(true, info.inputs), (false, info.outputs)] {
      for (index, port) in ports.enumerated() {
        let bytes = try port.byteCount()
        try model.checkExecution(lrtg_prepare_buffer(handle, input, index, bytes),
                                 "\(context) \(input ? "input" : "output") \(port)")
      }
    }
    prepared = true
  }

  func invoke(_ inputs: [String: Tensor]) throws -> [String: Tensor] {
    for (index, port) in info.inputs.enumerated() {
      guard let value = inputs[port.name] else { throw TFLiteError("Missing \(port.name) in \(context)") }
      try value.bytes.withUnsafeBytes { try write(index, $0) }
    }
    try run()
    var outputs: [String: Tensor] = [:]
    for (index, port) in info.outputs.enumerated() {
      try Task.checkCancellation()
      guard let type = port.type else { throw TFLiteError("Unsupported output \(port)") }
      var bytes = Data(count: try port.byteCount())
      try bytes.withUnsafeMutableBytes { try read(index, $0) }
      outputs[port.name] = Tensor(shape: port.shape, type: type, bytes: bytes)
    }
    return outputs
  }

  private func write(_ index: Int, _ data: UnsafeRawBufferPointer) throws {
    try model.checkExecution(lrtg_write(handle, index, data.baseAddress, data.count),
                             "\(context) input \(info.inputs[index])")
    written.insert(index)
  }

  private func read(_ index: Int, _ data: UnsafeMutableRawBufferPointer) throws {
    try model.checkExecution(lrtg_read(handle, index, data.baseAddress, data.count),
                             "\(context) output \(info.outputs[index])")
  }

  package func run() throws {
    defer { written.removeAll(keepingCapacity: true) }
    try Task.checkCancellation()
    if written.count != info.inputs.count {
      let missing = info.inputs.indices.filter { !written.contains($0) }.map { info.inputs[$0].name }
      throw TFLiteError("Missing inputs \(missing) in \(context)")
    }
    try model.checkExecution(lrtg_run(handle), context)
    try Task.checkCancellation()
  }

  // Audio reuses its own buffers across decoder steps.
  private func index(_ names: [String], in ports: [TFLiteModel.Port], type: Tensor.ElementType) throws -> Int {
    for name in names {
      guard let i = ports.firstIndex(where: { $0.name == name }) else { continue }
      guard ports[i].type == type else { break }
      return i
    }
    throw TFLiteError("Missing or incompatible graph tensor \(names[0]) in \(context)")
  }

  package func write(_ names: [String], _ value: Int32) throws {
    let i = try index(names, in: info.inputs, type: .int32)
    try withUnsafeBytes(of: value) { try write(i, $0) }
  }

  package func write(_ names: [String], _ values: ArraySlice<Float>) throws {
    let i = try index(names, in: info.inputs, type: .float32)
    try values.withUnsafeBytes { try write(i, $0) }
  }

  package func read(_ names: [String], into values: inout [Float]) throws {
    let i = try index(names, in: info.outputs, type: .float32)
    try values.withUnsafeMutableBytes { try read(i, $0) }
  }
}

struct NativeGraph {
  fileprivate let model: ModelGraph
  let signatures: [NativeSignature]

  init(_ source: GraphFile, compute: TFLiteModel.Compute) throws {
    try self.init(source, compute: compute, reusing: nil)
  }

  fileprivate init(_ source: GraphFile, compute: TFLiteModel.Compute, reusing previous: Environment?) throws {
    let environment = try previous ?? Environment(file: source.url.lastPathComponent)
    let graph = try source.compile { try ModelGraph($0, environment: environment, compute: compute) }
    model = graph
    var count = 0
    try check(lrtg_signature_count(graph.handle, &count), graph.file)
    guard count > 0 else { throw TFLiteError("No signatures in \(graph.file)") }
    signatures = try (0..<count).map { try NativeSignature(model: graph, index: $0) }
    guard Set(signatures.map(\.info.name)).count == count else {
      throw TFLiteError("Duplicate signature names in \(graph.file)")
    }
  }

  func open(key: String?) throws -> NativeSignature {
    guard !model.failed else { throw TFLiteError("Native execution failed for \(model.file). Reload the model.") }
    guard let signature = signatures.first(where: { key == nil ? signatures.count == 1 : $0.info.name == key }) else {
      let reason = key.map { "Missing signature '\($0)'" } ?? "Choose a signature"
      throw TFLiteError("\(reason) in \(model.file). Available signatures \(signatures.map(\.info.name))")
    }
    try signature.prepare()
    try Task.checkCancellation()
    return signature
  }

  func placement(_ compute: TFLiteModel.Compute) throws -> TFLiteModel.Placement {
    guard case .gpu = compute else { return .cpu }
    var gpu: Int32 = 0
    var total: Int32 = 0
    try check(lrtg_gpu_nodes(model.handle, &gpu, &total), model.file)
    return .init(gpuNodes: gpu, total: total)
  }
}

package final class GraphCache {
  private var current: (url: URL, compute: TFLiteModel.Compute, graph: NativeGraph)?

  package init() {}

  func load(_ source: GraphFile, compute: TFLiteModel.Compute) throws -> NativeGraph {
    try Task.checkCancellation()
    if let current, current.url == source.url, current.compute == compute, !current.graph.model.failed {
      return current.graph
    }
    let environment = current?.compute == compute ? current?.graph.model.environment : nil
    current = nil
    let graph = try NativeGraph(source, compute: compute, reusing: environment)
    try Task.checkCancellation()
    current = (source.url, compute, graph)
    return graph
  }

  package func open(_ url: URL, key: String? = nil, compute: TFLiteModel.Compute) throws -> NativeSignature {
    try load(GraphFile(url: url), compute: compute).open(key: key)
  }
}
#else
package protocol NativeSignature {
  func write(_ names: [String], _ value: Int32) throws
  func write(_ names: [String], _ values: ArraySlice<Float>) throws
  func read(_ names: [String], into values: inout [Float]) throws
  func run() throws
}

package final class GraphCache {
  package init() {}
  package func open(_ url: URL, key: String? = nil, compute: TFLiteModel.Compute) throws -> any NativeSignature {
    throw TFLiteError("The LiteRT runtime is unavailable")
  }
}
#endif
