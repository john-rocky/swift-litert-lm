import Foundation

private extension GraphPort {
  func channelConversion(input: Bool) -> String {
    let side = input ? "input" : "output"
    let type = self.type == "uint8" ? "UInt8" : "Int8"
    let source = input ? "pixels.floats" : "output.\(self.type)s"
    let target = input ? "codes" : "values"
    let offset = "Float(\(side)Zero[c])"
    let step = "\(side)Scale[c]"
    let formula = input ? "\(type)(clamping: Int((v / \(step) + \(offset)).rounded()))"
                        : "(Float(v) - \(offset)) * \(step)"
    return """
    let \(side)Scale: [Float] = \(scales)
    let \(side)Zero = \(zeros)
    let \(target) = try \(source).enumerated().map { i, v in
      let c = (i / \(channelStride)) % \(scales.count)
      return \(formula)
    }
    """
  }
}

extension GraphSample {
  /// The lines that turn the photo into the input, and the name they give it.
  func photoInput(_ plan: Recipe) -> (code: String, name: String) {
    let x = signature.inputs[0]
    let grid = plan.input
    var input = """
    let pixels = try Tensor(
      image: photo,
      width: \(grid.width), height: \(grid.height),
      \(plan.scale.parameters)layout: .\(grid.layout)
    )
    """
    var name = "pixels"
    if x.scales.count > 1 {
      input += "\n" + x.channelConversion(input: true)
      input += "\nlet input = try Tensor(codes, shape: \(x.shape))"
      name = "input"
    } else if x.type != "float32" {
      let convert: String
      if x.type == "float16" {
        convert = "Float16($0)"
      } else {
        let type = x.type == "uint8" ? "UInt8" : "Int8"
        let value = x.scales.first.map { "$0 / \($0) + (\(x.zeros.first ?? 0))" } ?? "$0"
        convert = "\(type)(clamping: Int((\(value)).rounded()))"
      }
      input += "\nlet codes = try pixels.floats.map { \(convert) }"
      input += "\nlet input = try Tensor(codes, shape: \(x.shape))"
      name = "input"
    } else if x.shape.count == 3 {
      input += "\nlet input = try Tensor(bytes: pixels.bytes, type: .float32, shape: \(x.shape))"
      name = "input"
    }
    return (input, name)
  }

  func picture(_ plan: Recipe) -> Sample {
    if let detections = plan.detections { return detector(plan, detections) }
    let x = signature.inputs[0], y = signature.outputs[0]
    let (input, name) = photoInput(plan)
    var run = """
    let result = try await graph.run([\(x.name.literal): \(name)]\(signatureArgument))
    guard let output = result[\(y.name.literal)] else {
      throw PredictionError.missingOutput
    }
    """
    var values = "output.floats"
    if y.scales.count > 1 {
      run += "\n" + y.channelConversion(input: false)
      values = "values"
    } else if y.type == "int8" || y.type == "uint8" {
      let scale = y.scales.first ?? (plan.kind == .picture || plan.kind == .matte ? 1 / 255 : 1)
      values = "output.\(y.type)s.map { (Float($0) - (\(y.zeros.first ?? 0))) * \(scale) }"
    }
    if y.scales.count <= 1 { values = "try " + values }
    let action: String
    let finish: String
    var helper = ""
    var returns = "CGImage"
    if let out = plan.output {
      let w = out.width, h = out.height, area = w * h
      switch plan.kind {
      case .picture:
        action = "Transform a photo and compare it with the original."
        if plan.inverted {
          finish = """
          // The page says to stretch the lines to their range and turn them round: dark strokes on white.
          let lines = \(values)
          let low = lines.min()!
          let span = max(lines.max()! - low, 1e-6)
          return try Tensor(lines.map { 1 - ($0 - low) / span }, shape: [\(h), \(w), 1]).cgImage()
          """
        } else if y.type.hasPrefix("float") && plan.outputScale == .unit {
          finish = "return try output.cgImage(layout: .\(out.layout))"
        } else {
          let adjust = plan.outputScale == .bytes ? ".map { $0 / 255 }" : plan.outputScale == .signed ? ".map { ($0 + 1) / 2 }" : ""
          finish = """
          let colors = \(values)\(adjust)
          return try Tensor(colors, shape: \(y.shape)).cgImage(layout: .\(out.layout))
          """
        }
      case .map:
        action = "Turn a photo into a heat map and compare them."
        finish = """
        let levels = \(values)
        let low = levels.min()!
        let span = max(levels.max()! - low, 1e-6)
        var rgb = [Float]()
        rgb.reserveCapacity(levels.count * 3)
        for level in levels {
          let t = (level - low) / span
          rgb += [t, 1 - abs(2 * t - 1), 1 - t]
        }
        return try Tensor(rgb, shape: [\(h), \(w), 3]).cgImage()
        """
      case .matte:
        action = "Cut out the foreground and put it on white."
        let plain = y.type.hasPrefix("float")
        finish = """
        let matte = try \(plain ? "output.cgImage(layout: .\(out.layout))" : "Tensor(\(values.replacingOccurrences(of: "try ", with: "")), shape: [\(h), \(w), 1]).cgImage()")

        // Draw the photo at its own size through the matte.
        let area = CGRect(x: 0, y: 0, width: photo.width, height: photo.height)
        guard let canvas = CGContext(
          data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { throw PredictionError.missingOutput }
        canvas.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        canvas.fill(area)
        canvas.clip(to: area, mask: matte)
        canvas.draw(photo, in: area)
        return canvas.makeImage()!
        """
      case .parts:
        action = "Color each region by its highest scoring class."
        let address = out.planar ? "channel * \(area) + pixel" : "pixel * \(out.channels) + channel"
        finish = """
        let scores = \(values)
        let palette = (0..<\(out.channels)).map(Self.color)
        var rgb = [Float]()
        rgb.reserveCapacity(\(area) * 3)
        for pixel in 0..<\(area) {
          func score(_ channel: Int) -> Float { scores[\(address)] }
          var best = 0
          for channel in 1..<\(out.channels) where score(channel) > score(best) {
            best = channel
          }
          rgb += palette[best]
        }
        return try Tensor(rgb, shape: [\(h), \(w), 3]).cgImage()
        """
        helper = """


          static func color(_ index: Int) -> [Float] {
            let angle = Float(index) * 2.4
            return [0, 2.1, 4.2].map { 0.5 + 0.45 * cos(angle + $0) }
          }
        """
      case .classes, .boxes, .points: preconditionFailure()
      }
    } else {
      action = "Choose a photo and see the three highest scoring classes."
      returns = "[(index: Int, score: Float)]"
      finish = """
      let scores = \(values)
      let peak = scores.max()!
      let probabilities = scores.allSatisfy { $0 >= 0 } && abs(scores.reduce(0, +) - 1) < 0.001
      let weights = probabilities ? scores : scores.map { exp($0 - peak) }
      let total = weights.reduce(0, +)
      let best = weights.indices.sorted { weights[$0] > weights[$1] }.prefix(3)
      return best.map { ($0, weights[$0] / total) }
      """
    }
    if plan.kind == .picture, !plan.inverted, plan.outputScale == .unit, x.type == "float32", y.type.hasPrefix("float"),
       plan.scale != .imageNet {
      let ambiguous = [x, y].contains { port in
        let sides = port.shape.suffix(3)
        return [1, 3].contains(sides.first!) && [1, 3].contains(sides.last!)
      }
      if !ambiguous {
        var options = plan.scale.parameters
        if !signature.name.isEmpty { options += "signature: \(signature.name.literal), " }
        if plan.enlarges != nil { options += "tileOverlap: 16, " }
        let code = """
        import CoreGraphics
        import LiteRTGraph

        struct Model: Sendable {
          private let graph: TFLiteModel

        \(initializer.indented(2))

        \(plan.evidence.indented(2))
          func predict(_ photo: CGImage) async throws -> CGImage {
            try await graph.image(from: photo\(options.isEmpty ? "" : ", " + options.dropLast(2)))
          }
        }
        """
        return Sample(summary: plan.enlarges.map { $0 > 1 ? "Enlarge a photo \($0) times and compare it with the original." : "Clean up a photo and compare it with the original." }
                        ?? "Transform a photo and compare it with the original.",
                      code: code, view: photoView(plan), camera: true)
      }
    }
    let code = """
    import CoreGraphics
    import Foundation
    import LiteRTGraph

    enum PredictionError: Error { case missingOutput }

    struct Model: Sendable {
      private let graph: TFLiteModel

    \(initializer.indented(2))

    \(plan.evidence.indented(2))
      func predict(_ photo: CGImage) async throws -> \(returns) {
    \(input.indented(4))
    \(run.indented(4))
    \(finish.indented(4))
      }\(helper)
    }
    """
    return Sample(summary: action, code: code, view: photoView(plan), camera: true)
  }
}
