import Foundation

public struct TFLiteError: LocalizedError, CustomStringConvertible {
  public let description: String
  public var errorDescription: String? { description }
  init(_ message: String) { description = message }
}

public struct Tensor: Sendable, Equatable {
  public enum ElementType: String, Sendable {
    #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
    case float16
    #endif
    case float32, int32, int64, uint8, int8, bool

    var size: Int {
      switch self {
      #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
      case .float16: return 2
      #endif
      case .float32, .int32: return 4
      case .int64: return 8
      case .uint8, .int8, .bool: return 1
      }
    }

    func byteCount(_ shape: [Int]) throws -> Int {
      guard shape.allSatisfy({ $0 >= 0 }) else { throw TFLiteError("Invalid \(self) shape \(shape)") }
      if shape.contains(0) { return 0 }
      return try shape.reduce(size) { count, length in
        guard length <= 2_000_000_000 / count else {
          throw TFLiteError("\(self) \(shape) exceeds the 2 GB tensor limit")
        }
        return count * length
      }
    }
  }

  public let shape: [Int]
  public let type: ElementType
  public let bytes: Data

  init(shape: [Int], type: ElementType, bytes: Data) {
    self.shape = shape
    self.type = type
    self.bytes = bytes
  }

  private init<T>(_ values: [T], _ shape: [Int], _ type: ElementType) throws {
    let count = try type.byteCount(shape) / type.size
    guard count == values.count else {
      throw TFLiteError("\(type) \(shape) needs \(count) elements, got \(values.count)")
    }
    self.init(shape: shape, type: type, bytes: values.withUnsafeBytes { Data($0) })
  }

  /// Keeps `bytes` without a copy, so weights can come straight from a mapped file.
  public init(bytes: Data, type: ElementType, shape: [Int]) throws {
    let needed = try type.byteCount(shape)
    guard bytes.count == needed else {
      throw TFLiteError("\(type) \(shape) needs \(needed) bytes, got \(bytes.count)")
    }
    self.init(shape: shape, type: type, bytes: bytes)
  }

  #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
  public init(_ values: [Float16], shape: [Int]) throws { try self.init(values, shape, .float16) }
  public var float16s: [Float16] { get throws { try values(.float16) } }
  #endif
  public init(_ values: [Float], shape: [Int]) throws { try self.init(values, shape, .float32) }
  public init(_ values: [Int32], shape: [Int]) throws { try self.init(values, shape, .int32) }
  public init(_ values: [Int64], shape: [Int]) throws { try self.init(values, shape, .int64) }
  public init(_ values: [UInt8], shape: [Int]) throws { try self.init(values, shape, .uint8) }
  public init(_ values: [Int8], shape: [Int]) throws { try self.init(values, shape, .int8) }
  public init(_ values: [Bool], shape: [Int]) throws {
    try self.init(values, shape, .bool)
  }

  private func values<T>(_ expected: ElementType) throws -> [T] {
    guard type == expected else { throw TFLiteError("Expected \(expected), got \(type) \(shape)") }
    // Data may be unaligned, so copy into aligned array storage.
    return Array(unsafeUninitializedCapacity: bytes.count / type.size) { buffer, count in
      _ = bytes.copyBytes(to: buffer)
      count = buffer.count
    }
  }

  func withFloats<Result>(_ body: ((Int) -> Float) -> Result) throws -> Result {
    try bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
      switch type {
      case .float32: return body { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
      #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
      case .float16: return body { Float(raw.loadUnaligned(fromByteOffset: $0 * 2, as: Float16.self)) }
      #endif
      default: throw TFLiteError("Expected a floating-point tensor, got \(type) \(shape)")
      }
    }
  }

  public var floats: [Float] {
    get throws {
      if type == .float32 { return try values(.float32) }
      return try withFloats { (0..<(bytes.count / type.size)).map($0) }
    }
  }
  public var int32s: [Int32] { get throws { try values(.int32) } }
  public var int64s: [Int64] { get throws { try values(.int64) } }
  public var uint8s: [UInt8] { get throws { try values(.uint8) } }
  public var int8s: [Int8] { get throws { try values(.int8) } }
  public var bools: [Bool] {
    get throws {
      let raw: [UInt8] = try values(.bool)
      return raw.map { $0 != 0 }
    }
  }

  /// Adds trailing zeros on each axis. Use only when the model expects zero as its padding value.
  public func padded(to target: [Int]) throws -> Tensor {
    guard shape.count == target.count, zip(shape, target).allSatisfy(<=) else {
      throw TFLiteError("Cannot pad \(shape) to \(target)")
    }
    guard let axis = shape.indices.last(where: { shape[$0] != target[$0] }) else { return self }
    var data = Data(count: try type.byteCount(target))
    if !bytes.isEmpty {
      // Copy the unchanged inner dimensions together.
      let rows = shape[..<axis].reduce(1, *)
      let width = bytes.count / rows
      bytes.withUnsafeBytes { source in
        data.withUnsafeMutableBytes { destination in
          for row in 0..<rows {
            var index = row
            var start = 0
            var stride = width / shape[axis] * target[axis]
            for i in shape[..<axis].indices.reversed() {
              start += (index % shape[i]) * stride
              index /= shape[i]
              stride *= target[i]
            }
            let offset = row * width
            destination[start..<(start + width)].copyBytes(from: source[offset..<(offset + width)])
          }
        }
      }
    }
    return Tensor(shape: target, type: type, bytes: data)
  }
}
