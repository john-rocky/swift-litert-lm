import Foundation

extension Detections {
  /// Two scores for each point, one along the width and one along the height (RTMPose).
  static func joints(_ signature: Signature, grid: Grid) -> Detections? {
    let outputs = signature.outputs
    guard outputs.count == 2, outputs.allSatisfy({ $0.type == "float32" && $0.shape.count == 3 && $0.shape[0] == 1 }),
          let count = outputs.first?.shape[1], outputs[1].shape[1] == count, (5...300).contains(count) else { return nil }
    let across = [1, count, 2 * grid.width], down = [1, count, 2 * grid.height]
    if outputs[0].shape == across, outputs[1].shape == down {
      return .joints(across: outputs[0].name, down: outputs[1].name, count: count)
    }
    if outputs[1].shape == across, outputs[0].shape == down {
      return .joints(across: outputs[1].name, down: outputs[0].name, count: count)
    }
    return nil
  }

  /// What the points are, and which of them a line connects.
  static func skeleton(count: Int, hint: String) -> (subject: String, bones: [(Int, Int)]) {
    func chain(_ points: Int...) -> [(Int, Int)] { Array(zip(points, points.dropFirst())) }
    let body = chain(15, 13, 11, 12, 14, 16) + chain(9, 7, 5, 6, 8, 10) + chain(5, 11) + chain(6, 12) + chain(3, 1, 0, 2, 4)
    func hand(_ wrist: Int) -> [(Int, Int)] {
      (0..<5).flatMap { finger in chain(wrist, wrist + 4 * finger + 1, wrist + 4 * finger + 2, wrist + 4 * finger + 3, wrist + 4 * finger + 4) }
    }
    switch count {
    case 17 where hint.contains("animal") || hint.contains("ap10k") || hint.contains("ap-10k"):
      return ("animal", chain(0, 2, 1) + chain(2, 3, 4) + chain(3, 5, 6, 7) + chain(3, 8, 9, 10) + chain(4, 11, 12, 13) + chain(4, 14, 15, 16))
    case 17: return ("person", body)
    case 21: return ("hand", hand(0))
    case 133: return ("person", body + hand(91) + hand(112))
    default: return (hint.contains("face") ? "face" : "subject", [])
    }
  }
}

extension GraphSample {
  func jointsCode(_ plan: Recipe, across: String, down: String, count: Int) -> String {
    let (w, h) = (plan.input.width, plan.input.height)
    let bones = Detections.skeleton(count: count, hint: source.hint).bones.map { "(\($0.0), \($0.1))" }
    let rows = stride(from: 0, to: bones.count, by: 8).map { bones.dropFirst($0).prefix(8).joined(separator: ", ") }
    let lines = bones.isEmpty ? "[]" : "[\n    " + rows.joined(separator: ",\n    ") + "\n  ]"
    return """
    import CoreGraphics
    import LiteRTGraph

    enum PredictionError: Error { case missingOutput }

    struct Joint: Identifiable, Sendable {
      let id: Int
      let score: Float
      let place: CGPoint  // 0…1 of the photo, from the top left
    }

    struct Model: Sendable {
      /// The joints that a line connects.
      static let bones: [(Int, Int)] = \(lines)
      private let graph: TFLiteModel

    \(initializer.indented(2))

    \(plan.evidence.indented(2))
      func predict(_ photo: CGImage) async throws -> [Joint] {
        // The whole photo in the middle of the input, gray where its shape differs.
        let scale = min(\(w) / CGFloat(photo.width), \(h) / CGFloat(photo.height))
        let size = CGSize(width: CGFloat(photo.width) * scale, height: CGFloat(photo.height) * scale)
        let area = CGRect(origin: CGPoint(x: (\(w) - size.width) / 2, y: (\(h) - size.height) / 2), size: size)
        guard let canvas = CGContext(
          data: nil, width: \(w), height: \(h), bitsPerComponent: 8, bytesPerRow: 0,
          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { throw PredictionError.missingOutput }
        canvas.setFillColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1)
        canvas.fill(CGRect(x: 0, y: 0, width: \(w), height: \(h)))
        canvas.interpolationQuality = .high
        canvas.draw(photo, in: area)
        let pixels = try Tensor(
          image: canvas.makeImage()!,
          width: \(w), height: \(h),
          \(plan.scale.parameters)layout: .\(plan.input.layout)
        )
        let result = try await graph.run([\(signature.inputs[0].name.literal): pixels]\(signatureArgument))
        guard let across = try result[\(across.literal)]?.floats, let down = try result[\(down.literal)]?.floats else {
          throw PredictionError.missingOutput
        }
        // Each joint has two scores for every pixel column and two for every row. The highest ones say where it is.
        return (0..<\(count)).map { joint in
          let columns = across[(joint * \(2 * w))..<((joint + 1) * \(2 * w))]
          let rows = down[(joint * \(2 * h))..<((joint + 1) * \(2 * h))]
          let x = columns.indices.max { columns[$0] < columns[$1] }!
          let y = rows.indices.max { rows[$0] < rows[$1] }!
          return Joint(id: joint, score: min(columns[x], rows[y]), place: CGPoint(
            x: (CGFloat(x - columns.startIndex) / 2 - area.minX) / size.width,
            y: (CGFloat(y - rows.startIndex) / 2 - area.minY) / size.height))
        }
      }
    }
    """
  }

  func jointsPreview(count: Int) -> String {
    let (subject, bones) = Detections.skeleton(count: count, hint: source.hint), dot = count > 50 ? 4 : 8
    return """
    Image(uiImage: photo)
      .resizable()
      .scaledToFit()
      .overlay {
        Canvas { context, size in
          let places = joints.map { CGPoint(x: $0.place.x * size.width, y: $0.place.y * size.height) }
          let sure = joints.map { $0.score > 0.3 }\(bones.isEmpty ? "" : """

          for (a, b) in Model.bones where sure[a] && sure[b] {
            context.stroke(Path { $0.addLines([places[a], places[b]]) }, with: .color(.yellow), lineWidth: 3)
          }
    """)
          for (place, sure) in zip(places, sure) where sure {
            context.fill(Path(ellipseIn: CGRect(x: place.x - \(dot / 2), y: place.y - \(dot / 2), width: \(dot), height: \(dot))), with: .color(.red))
          }
        }
        .allowsHitTesting(false)
      }
    Text("Works best with one \(subject) that fills the photo.").foregroundStyle(.secondary)
    """
  }
}
