import Foundation

/// The picture that overlapping tiles add up to. Each tile fades out toward its edges, so no seam shows.
struct TileCanvas {
  let width, height, channels: Int
  private var sums: [Float]
  private var weights: [Float]

  init(width: Int, height: Int, channels: Int) {
    (self.width, self.height, self.channels) = (width, height, channels)
    sums = [Float](repeating: 0, count: width * height * channels)
    weights = [Float](repeating: 0, count: width * height)
  }

  static func starts(_ length: Int, tile: Int, overlap: Int) -> [Int] {
    length <= tile ? [0] : Array(stride(from: 0, to: length - tile, by: tile - overlap)) + [length - tile]
  }

  mutating func add(_ tile: Tensor, as shape: Tensor.ImageShape, x: Int, y: Int, fade: Int) throws {
    func ramp(_ i: Int, _ count: Int) -> Float { min(1, (Float(min(i, count - 1 - i)) + 0.5) / Float(max(1, fade))) }
    let across = (0..<shape.width).map { ramp($0, shape.width) }
    let area = shape.width * shape.height
    try tile.withFloats { value in
      for row in 0..<min(shape.height, height - y) {
        let down = ramp(row, shape.height)
        for column in 0..<min(shape.width, width - x) {
          let weight = across[column] * down, target = (y + row) * width + x + column
          weights[target] += weight
          for channel in 0..<channels {
            let source = shape.layout.index(row * shape.width + column, channel, pixels: area, channels: channels)
            sums[target * channels + channel] += weight * value(source)
          }
        }
      }
    }
  }

  func picture() throws -> Tensor {
    let values = sums.indices.map { sums[$0] / weights[$0 / channels] }
    return try Tensor(values, shape: [height, width, channels])
  }
}

extension TFLiteModel {
  func image(rgba: [UInt8], width: Int, height: Int, overlap: Int, mean: Float, std: Float, plan: ImagePlan) throws -> Tensor {
    let input = plan.input, port = plan.signature.inputs[0], name = plan.signature.outputs[0].name
    guard let output = plan.output, output.width % input.width == 0,
          output.width / input.width == output.height / input.height, output.height % input.height == 0 else {
      throw TFLiteError("Tiles need an output as large as the input, or a whole number of times larger, got \(plan.signature)")
    }
    guard overlap >= 0, overlap <= min(input.width, input.height) / 2 else {
      throw TFLiteError("Expected tileOverlap in 0...\(min(input.width, input.height) / 2), got \(overlap)")
    }
    let scale = output.width / input.width
    var canvas = TileCanvas(width: width * scale, height: height * scale, channels: output.channels)
    for y in TileCanvas.starts(height, tile: input.height, overlap: overlap) {
      for x in TileCanvas.starts(width, tile: input.width, overlap: overlap) {
        try Task.checkCancellation()
        var tile = [UInt8]()
        tile.reserveCapacity(input.width * input.height * 4)
        for row in 0..<input.height {
          let line = min(height - 1, y + row) * width
          for column in 0..<input.width {
            let pixel = 4 * (line + min(width - 1, x + column))
            tile += rgba[pixel..<(pixel + 4)]
          }
        }
        let pixels = try Tensor(rgba: tile, width: input.width, height: input.height,
                                mean: [mean], std: [std], layout: input.layout)
        let result = try run([port.name: Tensor(shape: port.shape, type: pixels.type, bytes: pixels.bytes)],
                             signature: plan.signature.name)
        guard let part = result[name] else { throw TFLiteError("Missing image output '\(name)'") }
        try canvas.add(part, as: output, x: x * scale, y: y * scale, fade: overlap * scale)
      }
    }
    return try canvas.picture()
  }
}
