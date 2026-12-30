extension TFLiteModel {
  public struct Port: Sendable, Equatable, CustomStringConvertible {
    public let name: String
    /// A dynamic dimension is shown as -1.
    public let shape: [Int]
    let typeName: String

    public struct Quantization: Sendable, Equatable {
      public let scale: Float
      public let zeroPoint: Int64
    }

    /// Only whole-tensor quantization has a single scale and zero point.
    public internal(set) var quantization: Quantization? = nil
    public internal(set) var isPerChannelQuantized = false

    /// Nil when the model uses an element type Tensor cannot carry.
    public var type: Tensor.ElementType? { Tensor.ElementType(rawValue: typeName) }
    public var description: String { "\(name): \(typeName) \(shape)" }

    func byteCount() throws -> Int {
      guard !shape.contains(-1) else { throw TFLiteError("Unsupported dynamic shape for \(self)") }
      guard let type else { throw TFLiteError("Unsupported element type for \(self)") }
      return try type.byteCount(shape)
    }
  }

  public struct Signature: Sendable, Equatable {
    public let name: String
    public let inputs: [Port]
    public let outputs: [Port]

    func validate() throws {
      for ports in [inputs, outputs] {
        var names = Set<String>()
        for port in ports {
          guard names.insert(port.name).inserted else { throw TFLiteError("Duplicate port \(name).\(port.name)") }
          _ = try port.byteCount()
        }
      }
    }

    private func matches(_ values: [String: Tensor]) -> Bool {
      inputs.count == values.count && inputs.allSatisfy { port in
        guard let value = values[port.name] else { return false }
        return value.type == port.type && value.shape == port.shape
      }
    }

    static func select(_ signatures: [Self], named name: String?, inputs: [String: Tensor]) throws -> Self {
      let candidates = signatures.filter { signature in
        if let name { return name == signature.name }
        return signature.matches(inputs)
      }
      if candidates.count == 1 {
        let selected = candidates[0]
        try selected.validate()
        if name == nil || selected.matches(inputs) { return selected }
      }

      let choices = signatures.map { signature in
        let ports = signature.inputs.map(\.description).joined(separator: ", ")
        var detail = "\(signature.name)(\(ports))"
        do { try signature.validate() } catch { detail += " (\(error.localizedDescription))" }
        return detail
      }
      let supplied = inputs.map { "\($0.key): \($0.value.type) \($0.value.shape)" }.sorted().joined(separator: ", ")
      let reason: String
      if let name, candidates.isEmpty {
        reason = "Unknown signature '\(name)'"
      } else if let name {
        reason = "Inputs do not match signature '\(name)'"
      } else {
        reason = candidates.count > 1 ? "Ambiguous inputs" : "No exact match"
      }
      throw TFLiteError("\(reason) for (\(supplied)). Available signatures: \(choices.joined(separator: ", "))")
    }
  }
}
