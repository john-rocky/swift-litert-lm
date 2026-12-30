#if os(macOS)
import Foundation
import LiteRTGraph

extension GraphSample {
  func checked(_ url: URL, plan: Recipe?) async throws -> String {
    var sample = [String: Tensor]()
    for port in signature.inputs {
      guard let type = Tensor.ElementType(rawValue: port.type) else {
        throw Problem("This Mac cannot run \(port.type), use --no-check to target iPhone.")
      }
      if let plan {
        sample[port.name] = try port.testImage(plan)
      } else {
        sample[port.name] = try Tensor(bytes: Data(count: port.bytes), type: type, shape: port.shape)
      }
    }
    let key = signature.name.isEmpty ? nil : signature.name
    do {
      let checked = try await TFLiteModel.checked(contentsOf: url, sample: sample, signature: key)
      let start = ContinuousClock.now
      _ = try await checked.model.run(sample, signature: key)
      let time = start.duration(to: .now)
      if case .gpu(let precision) = checked.compute {
        if case .cpu = checked.model.placement {
          print("Mac CPU fallback took \(time), GPU agreement unavailable.")
          return ".cpu(threads: 4)"
        }
        let score = String(format: "%.5f", checked.agreement)
        print("Mac \(checked.model.placement) \(precision) took \(time), GPU setting agrees with CPU (cosine \(score)).")
        return ".gpu(.\(precision))"
      }
      print("Mac CPU took \(time), no GPU setting ran and agreed with CPU.")
      return ".cpu(threads: 4)"
    } catch {
      throw Problem("LiteRT could not run the sample (\(error.localizedDescription.oneLine)), try another export.")
    }
  }
}

private extension GraphPort {
  func testImage(_ plan: Recipe) throws -> Tensor {
    let grid = plan.input
    let area = grid.width * grid.height
    var floats = [Float](repeating: 0, count: area * 3)
    let means: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]
    for i in 0..<area {
      let x = Float(i % grid.width) / Float(grid.width)
      let y = Float(i / grid.width) / Float(grid.height)
      for (c, v) in [x, y, (x * 8 + y * 4).truncatingRemainder(dividingBy: 1)].enumerated() {
        let index = grid.planar ? c * area + i : i * 3 + c
        switch plan.scale {
        case .unit: floats[index] = v
        case .signed: floats[index] = 2 * v - 1
        case .centered: floats[index] = v - 0.5
        case .bytes: floats[index] = 255 * v
        case .imageNet: floats[index] = (v - means[c]) / std[c]
        }
      }
    }
    func code(_ i: Int) -> Int {
      let channel = scales.count > 1 ? i / channelStride % scales.count : 0
      let scale = scales.isEmpty ? 1 : scales[channel]
      let zero = zeros.isEmpty ? 0 : zeros[channel]
      return Int((floats[i] / scale + Float(zero)).rounded())
    }
    switch type {
    case "uint8": return try Tensor(floats.indices.map { UInt8(clamping: code($0)) }, shape: shape)
    case "int8": return try Tensor(floats.indices.map { Int8(clamping: code($0)) }, shape: shape)
    #if !arch(x86_64)
    case "float16": return try Tensor(floats.map { Float16($0) }, shape: shape)
    #endif
    default: return try Tensor(floats, shape: shape)
    }
  }
}
#endif
