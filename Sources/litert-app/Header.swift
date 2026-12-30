import Foundation

struct GraphPort: Equatable {
  let name: String
  let shape: [Int]
  let type: String
  var scales: [Float] = []
  var zeros: [Int64] = []
  var axis = 0
  /// Mean and deviation for 0…255 pixels, when the file states them.
  var normalization: [Float] = []

  var bytes: Int {
    get throws {
      let widths = ["float32": 4, "float16": 2, "int32": 4, "int64": 8, "int8": 1, "uint8": 1, "bool": 1]
      guard let width = widths[type] else {
        throw Problem("Tensor cannot carry \(type), export \(name.oneLine) as float32 or int32.")
      }
      var count = width
      for n in shape {
        guard n >= 0 else { throw Problem("The size of \(name.oneLine) is not fixed. Export the model with fixed input sizes.") }
        guard count == 0 || n <= 2_000_000_000 / count else {
          throw Problem("\(name.oneLine) exceeds LiteRTGraph’s 2 GB tensor limit, reduce the input size.")
        }
        count *= n
      }
      return count
    }
  }
}

struct Signature {
  let name: String
  let inputs: [GraphPort]
  let outputs: [GraphPort]

  func validate() throws {
    for ports in [inputs, outputs] {
      guard Set(ports.map(\.name)).count == ports.count else {
        throw Problem("Ambiguous tensor names, export a signature with distinct names.")
      }
      for port in ports { _ = try port.bytes }
    }
    guard !outputs.isEmpty else { throw Problem("No output tensor, export a signature with a result.") }
  }
}

struct Header {
  let primary: Signature
  let signatures: [Signature]
  let labels: [String]

  var entry: Signature {
    get throws {
      guard Set(signatures.map(\.name)).count == signatures.count else {
        throw Problem("Duplicate signatures, export distinct signature names.")
      }
      let choices = signatures.isEmpty ? [primary] : signatures
      let selected = choices.first { $0.name == "serving_default" && (try? $0.validate()) != nil }
        ?? choices.first { (try? $0.validate()) != nil } ?? choices[0]
      try selected.validate()
      return selected
    }
  }
}

// FlatBuffer table fields are offsets from the table, references from the field.
struct HeaderReader {
  let bytes: Ranges

  private func uint(_ i: Int) throws -> Int { Int(try bytes.read(UInt32.self, i)) }
  private func int(_ i: Int) throws -> Int { Int(try bytes.read(Int32.self, i)) }
  private func short(_ i: Int) throws -> Int { Int(try bytes.read(UInt16.self, i)) }

  private func field(_ table: Int, _ slot: Int) throws -> Int? {
    let vtable = try table - int(table)
    let length = try short(vtable)
    guard length >= 4, length % 2 == 0 else { throw malformed }
    try bytes.check(vtable, length)
    let width = try short(vtable + 2)
    try bytes.check(table, width)
    let index = 4 + 2 * slot
    guard index < length else { return nil }
    let offset = try short(vtable + index)
    if offset == 0 { return nil }
    guard offset >= 4, offset < width else { throw malformed }
    return table + offset
  }

  private func target(_ i: Int) throws -> Int {
    let distance = try uint(i)
    guard distance >= 4 else { throw malformed }
    try bytes.check(i + distance, 4)
    return i + distance
  }

  private func vector(_ table: Int, _ slot: Int, stride: Int = 4, limit: Int = 100_000) throws -> [Int] {
    guard let offset = try field(table, slot) else { return [] }
    let base = try target(offset)
    let count = try uint(base)
    guard count <= limit else { throw malformed }
    try bytes.check(base + 4, count * stride)
    return (0..<count).map { base + 4 + $0 * stride }
  }

  private func string(_ table: Int, _ slot: Int) throws -> String {
    guard let offset = try field(table, slot) else { return "" }
    let base = try target(offset)
    let count = try uint(base)
    guard count <= 65536, let value = try String(data: bytes.data(base + 4, count), encoding: .utf8),
          !value.contains("\0") else { throw malformed }
    return value
  }

  private func port(_ table: Int, alias: String?) throws -> GraphPort {
    let types = ["float32", "float16", "int32", "uint8", "int64", "string", "bool", "int16", "complex64",
                 "int8", "float64", "complex128", "uint64", "resource", "variant", "uint32", "uint16",
                 "int4", "bfloat16", "int2", "uint4", "float8_e4m3fn", "float8_e5m2"]
    let index = try field(table, 1).map { Int(try bytes.read(UInt8.self, $0)) } ?? 0
    let shape = try vector(table, 7, limit: 128).map(int)
    var port = try GraphPort(name: alias ?? string(table, 3),
                        shape: shape.isEmpty ? vector(table, 0, limit: 128).map(int) : shape,
                        type: index < types.count ? types[index] : "type \(index)")
    if let offset = try field(table, 4) {
      let quant = try target(offset)
      port.scales = try vector(quant, 2).map { Float(bitPattern: try bytes.read(UInt32.self, $0)) }
      port.zeros = try vector(quant, 3, stride: 8).map { try bytes.read(Int64.self, $0) }
      port.axis = try field(quant, 6).map(int) ?? 0
    }
    return port
  }

  // The tensor notes that MediaPipe and TensorFlow Hub pack into a model say how to scale its pixels.
  private func normalization(_ model: Int) throws -> [Float] {
    let buffers = try vector(model, 4, limit: 1_000_000)
    for entry in try vector(model, 6, limit: 1024) {
      let item = try target(entry)
      guard try string(item, 0) == "TFLITE_METADATA" else { continue }
      let index = try field(item, 1).map(uint) ?? 0
      guard buffers.indices.contains(index), let data = try field(target(buffers[index]), 0) else { continue }
      let notes = try target(target(data) + 4)
      guard let graph = try vector(notes, 3, limit: 64).first,
            let input = try vector(target(graph), 2, limit: 64).first else { continue }
      for step in try vector(target(input), 4, limit: 64) {
        let unit = try target(step)
        guard let kind = try field(unit, 0), try bytes.read(UInt8.self, kind) == 1,
              let options = try field(unit, 1).map(target) else { continue }
        func value(_ slot: Int) throws -> Float? {
          let list = try vector(options, slot, limit: 16).map { Float(bitPattern: try bytes.read(UInt32.self, $0)) }
          return list.allSatisfy { $0 == list.first } ? list.first : nil
        }
        if let mean = try value(0), let std = try value(1), std > 0 { return [mean, std] }
      }
    }
    return []
  }

  // Local exports can lose trailing weights while leaving every signature intact.
  private func checkBuffers(_ model: Int) throws {
    for entry in try vector(model, 4, limit: 1_000_000) {
      let table = try target(entry)
      if let pointer = try field(table, 0) {
        let start = try target(pointer)
        try bytes.check(start + 4, uint(start))
      }
      if let pointer = try field(table, 1) {
        let offset = try bytes.read(UInt64.self, pointer)
        if offset <= 1 { continue }
        guard let length = try field(table, 2),
              let start = Int(exactly: offset),
              let count = Int(exactly: try bytes.read(UInt64.self, length)) else { throw malformed }
        try bytes.check(start, count)
      }
    }
  }

  func read() throws -> Header {
    guard try bytes.data(4, 4) == Data("TFL3".utf8) else { throw malformed }
    let model = try target(0)
    guard let version = try field(model, 0), try uint(version) == 3 else { throw malformed }
    if bytes.local { try checkBuffers(model) }
    let graphs = try vector(model, 2)
    guard !graphs.isEmpty else { throw malformed }
    let pixels = (try? normalization(model)) ?? []
    func signature(_ definition: Int?) throws -> Signature {
      let index = try definition.flatMap { try field($0, 4) }.map(uint) ?? 0
      guard graphs.indices.contains(index) else { throw malformed }
      let graph = try target(graphs[index])
      let tensors = try vector(graph, 0, limit: 1_000_000)
      func ports(_ side: Int) throws -> [GraphPort] {
        let entries = try vector(definition ?? graph, definition == nil ? side + 1 : side, limit: 4096)
        return try entries.map { item in
          let reference = try definition.map { _ in try target(item) }
          let number = try reference.map { try field($0, 1).map(uint) ?? 0 } ?? uint(item)
          guard tensors.indices.contains(number) else { throw malformed }
          return try port(target(tensors[number]), alias: reference.map { try string($0, 0) })
        }
      }
      var inputs = try ports(0)
      if inputs.count == 1 { inputs[0].normalization = pixels }
      return try Signature(name: definition.map { try string($0, 2) } ?? "", inputs: inputs, outputs: ports(1))
    }
    let primary = try signature(nil)
    let definitions = try vector(model, 7, limit: 1024).map { try signature(target($0)) }
    guard !primary.outputs.isEmpty || !definitions.isEmpty else { throw malformed }
    return try Header(primary: primary, signatures: definitions, labels: bytes.labels())
  }
}
