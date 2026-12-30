import Foundation

extension TFLiteModel {
  /// A model on the fastest setting whose answer to a sample agrees with the CPU's.
  public struct Checked: Sendable {
    public let model: TFLiteModel
    public let compute: Compute
    /// 1 is the same answer. The lowest cosine over the outputs, against the CPU.
    public let agreement: Double
  }

  /// A GPU can return a wrong picture without an error. This compares each setting with the CPU on one sample, from
  /// the fastest to the most exact one, and keeps the CPU when none agrees. It loads the model several times:
  /// call it once for a new model and remember `compute`.
  public static func checked(contentsOf url: URL, sample: [String: Tensor], signature: String? = nil,
                             agreement: Double = 0.99, threads: Int32 = 4) async throws -> Checked {
    #if canImport(CLiteRTGraph)
    return try await checked(sample: sample, signature: signature, agreement: agreement, threads: threads) {
      try await TFLiteModel(contentsOf: url, compute: $0)
    }
    #else
    throw TFLiteError("LiteRT is not available on this platform")
    #endif
  }

  static func checked(sample: [String: Tensor], signature: String?, agreement: Double, threads: Int32,
                      open: (Compute) async throws -> TFLiteModel) async throws -> Checked {
    let cpu = try await open(.cpu(threads: threads))
    let expected = try await cpu.run(sample, signature: signature)
    for compute in [Compute.gpu(.float16), .gpu(.float16WithFloat32Sums), .gpu(.float32)] {
      try Task.checkCancellation()
      // A setting that does not open or run is one that does not agree.
      guard let model = try? await open(compute),
            let result = try? await model.run(sample, signature: signature) else { continue }
      let score = try cosine(result, expected)
      if score >= agreement { return Checked(model: model, compute: compute, agreement: score) }
    }
    try Task.checkCancellation()
    return Checked(model: cpu, compute: .cpu(threads: threads), agreement: 1)
  }

  private static func cosine(_ result: [String: Tensor], _ expected: [String: Tensor]) throws -> Double {
    var lowest = 1.0
    for (name, right) in expected {
      guard let left = result[name], left.shape == right.shape, left.type == right.type else { return 0 }
      let (a, b) = (try left.numbers, try right.numbers)
      var ab = 0.0, aa = 0.0, bb = 0.0
      for i in a.indices {
        guard a[i].isFinite || a[i] == b[i] || (a[i].isNaN && b[i].isNaN) else { return 0 }
        guard a[i].isFinite, b[i].isFinite else { continue }
        ab += a[i] * b[i]
        aa += a[i] * a[i]
        bb += b[i] * b[i]
      }
      lowest = min(lowest, aa == bb && ab == aa ? 1 : aa * bb > 0 ? ab / (aa * bb).squareRoot() : 0)
    }
    return lowest
  }
}

private extension Tensor {
  var numbers: [Double] {
    get throws {
      switch type {
      case .float32, .float16: return try floats.map(Double.init)
      case .int32: return try int32s.map(Double.init)
      case .int64: return try int64s.map(Double.init)
      case .uint8: return try uint8s.map(Double.init)
      case .int8: return try int8s.map(Double.init)
      case .bool: return try bools.map { $0 ? 1 : 0 }
      }
    }
  }
}
