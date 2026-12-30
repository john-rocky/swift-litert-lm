import Foundation

#if canImport(LiteRTGraph)
import LiteRTGraph

private func check(_ result: lrtg_result, in context: String? = nil) throws {
  if result.code != 0 {
    let prefix = context.map { "\($0): " } ?? ""
    throw AudioError.message("\(prefix)\(String(cString: result.message)) (\(result.code))")
  }
}

private final class Environment {
  let handle: OpaquePointer

  init() throws {
    var pointer: OpaquePointer?
    try check(lrtg_environment_open(&pointer))
    guard let pointer else { throw AudioError.message("LiteRT returned no environment") }
    handle = pointer
  }

  deinit { lrtg_environment_close(handle) }
}

private final class ModelGraph {
  let environment: Environment
  let file: String
  let handle: OpaquePointer
  private(set) var failed = false

  func checkExecution(_ result: lrtg_result) throws {
    if result.code != 0 { failed = true }
    try check(result, in: file)
  }

  init(_ url: URL, environment: Environment, backend: AudioBackend) throws {
    self.environment = environment
    file = url.lastPathComponent
    var pointer: OpaquePointer?
    try check(lrtg_model_open(environment.handle, url.path, backend.isGPU, backend.threads, &pointer), in: file)
    guard let pointer else { throw AudioError.message("LiteRT returned no model for \(file)") }
    handle = pointer
  }

  deinit { lrtg_model_close(handle) }
}

private final class Signature: GraphSignature {
  private struct Tensor {
    let index: Int
    let bytes: Int
    let type: lrtg_type
  }

  private let model: ModelGraph
  private let context: String
  private let handle: OpaquePointer
  private var inputs: [String: Tensor] = [:]
  private var outputs: [String: Tensor] = [:]

  init(model: ModelGraph, key: String?) throws {
    self.model = model
    context = key.map { "\(model.file) (\($0))" } ?? model.file
    var pointer: OpaquePointer?
    let result = key.map { lrtg_signature_open(model.handle, $0, &pointer) }
      ?? lrtg_signature_open(model.handle, nil, &pointer)
    try check(result, in: context)
    guard let pointer else { throw AudioError.message("LiteRT returned no signature for \(context)") }
    handle = pointer
    inputs = try tensors(input: true)
    outputs = try tensors(input: false)
  }

  deinit { lrtg_signature_close(handle) }

  private func tensors(input: Bool) throws -> [String: Tensor] {
    var count = 0
    try check(lrtg_tensor_count(handle, input, &count), in: context)
    var tensors: [String: Tensor] = [:]
    for index in 0..<count {
      var item = lrtg_tensor()
      try check(lrtg_tensor_info(handle, input, index, &item), in: context)
      guard let name = item.name else { throw AudioError.message("A graph tensor in \(context) has no name") }
      tensors[String(cString: name)] = Tensor(index: index, bytes: item.bytes, type: item.type)
    }
    return tensors
  }

  private func tensor(_ names: [String], input: Bool, bytes: Int, type: lrtg_type) throws -> Tensor {
    let table = input ? inputs : outputs
    guard let tensor = names.lazy.compactMap({ table[$0] }).first,
          tensor.bytes == bytes, tensor.type == type else {
      throw AudioError.message("Missing or incompatible graph tensor \(names[0]) in \(context)")
    }
    return tensor
  }

  func write(_ names: [String], _ value: Int32) throws {
    try withUnsafeBytes(of: value) { data in
      let item = try tensor(names, input: true, bytes: data.count, type: LRTG_INT32)
      try model.checkExecution(lrtg_write(handle, item.index, data.baseAddress, data.count))
    }
  }

  func write(_ names: [String], _ values: ArraySlice<Float>) throws {
    try values.withUnsafeBytes { data in
      let item = try tensor(names, input: true, bytes: data.count, type: LRTG_FLOAT32)
      try model.checkExecution(lrtg_write(handle, item.index, data.baseAddress, data.count))
    }
  }

  func read(_ names: [String], into values: inout [Float]) throws {
    try values.withUnsafeMutableBytes { data in
      let item = try tensor(names, input: false, bytes: data.count, type: LRTG_FLOAT32)
      try model.checkExecution(lrtg_read(handle, item.index, data.baseAddress, data.count))
    }
  }

  func run() throws {
    try Task.checkCancellation()
    try model.checkExecution(lrtg_run(handle))
    try Task.checkCancellation()
  }
}

final class GraphCache {
  private var environment: Environment?
  private var current: (url: URL, model: ModelGraph)?
  private var signatures: [String?: Signature] = [:]

  func open(_ url: URL, key: String? = nil, backend: AudioBackend) throws -> any GraphSignature {
    try Task.checkCancellation()
    if current?.url != url || current?.model.failed == true {
      signatures.removeAll()
      current = nil
      let environment = try self.environment ?? Environment()
      self.environment = environment
      current = (url, try ModelGraph(url, environment: environment, backend: backend))
    }
    if let signature = signatures[key] { return signature }
    try Task.checkCancellation()
    guard let model = current?.model else { throw AudioError.message("No compiled graph") }
    let signature = try Signature(model: model, key: key)
    signatures[key] = signature
    return signature
  }
}
#else
final class GraphCache {
  func open(_ url: URL, key: String? = nil, backend: AudioBackend) throws -> any GraphSignature {
    throw AudioError.unsupportedPlatform
  }
}
#endif
