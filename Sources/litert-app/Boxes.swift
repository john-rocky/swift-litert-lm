import Foundation

/// How the boxes of an object detector sit in its outputs.
enum Detections {
  /// YOLOX: one row for each cell of three grids, with its box, a confidence and one score for each class. It takes BGR.
  case cells(output: String, classes: Int)
  /// Finished boxes, as MediaPipe and the TensorFlow detection tools export them: edges, class and score.
  case list(boxes: String, classes: String, scores: String)
  /// Points on a body, a hand or a face.
  case joints(across: String, down: String, count: Int)

  init?(_ signature: Signature, grid: Grid, hint: String) {
    if let joints = Self.joints(signature, grid: grid) {
      self = joints
      return
    }
    let outputs = signature.outputs
    guard outputs.allSatisfy({ $0.type == "float32" }) else { return nil }
    if outputs.count == 1, hint.contains("yolox"), let shape = outputs.first?.shape, shape.count == 3, shape[0] == 1, shape[2] > 5,
       shape[1] == [8, 16, 32].reduce(0, { $0 + (grid.width / $1) * (grid.height / $1) }) {
      self = .cells(output: outputs[0].name, classes: shape[2] - 5)
      return
    }
    let boxes = outputs.filter { $0.shape.count == 3 && $0.shape[0] == 1 && $0.shape[2] == 4 }
    guard outputs.count == 4, boxes.count == 1, let count = boxes.first?.shape[1], count > 1, count <= 1000 else { return nil }
    let lists = outputs.filter { $0.shape == [1, count] }
    guard lists.count == 2, let scores = lists.firstIndex(where: { $0.name.lowercased().contains("score") }) else { return nil }
    self = .list(boxes: boxes[0].name, classes: lists[1 - scores].name, scores: lists[scores].name)
  }
}

extension Recipe {
  init?(detector signature: Signature, source: Source, packed: [String]) {
    let hint = source.hint, card = source.card.lowercased()
    guard signature.inputs.count == 1, let x = signature.inputs.first, x.imageCompatible,
          let grid = Grid(x.shape, input: true, hint: card),
          let detections = Detections(signature, grid: grid, hint: hint) else { return nil }
    if case .joints = detections { kind = .points } else { kind = .boxes }
    input = grid
    (output, crop, enlarges, outputScale, inverted) = (nil, nil, nil, .unit, false)
    self.detections = detections
    let read = Scale.read(source.card, input: x)
    var facts = "\(x.type) \(x.shape) \(grid.layout.uppercased())", guesses = [String]()
    switch detections {
    case .cells(_, let classes):
      scale = .bytes
      let own = Labels.find(source, packed: packed, count: classes)
      if case .none = own, classes == 80 { labels = .inline(Labels.coco) } else { labels = own }
      facts += " in BGR, 0…255 → boxes in cells of 8, 16 and 32 pixels, \(classes) classes"
    case .list:
      scale = read?.0 ?? .signed
      let files = source.siblings.filter { $0.name.lowercased().hasSuffix(".txt") && $0.name.lowercased().contains("label") }
      if !packed.isEmpty { labels = .inline(packed) }
      else if let file = files.first { labels = .text(source.base.appendingPathComponent(file.name)) }
      else { labels = .none }
      facts += " → boxes, classes and scores"
      if let read { facts += ", \(read.0.rawValue) from \(read.1)" } else { guesses.append("\(scale.rawValue) input") }
    case .joints(_, _, let count):
      let means = source.card.contains("123.675")
      (scale, labels) = (means ? .imageNet : read?.0 ?? .imageNet, .none)
      facts += " → \(count) points"
      if means || read != nil { facts += ", \(scale.rawValue) from page" } else { guesses.append("ImageNet input") }
    }
    evidence = "// Read: \(facts)." + (guesses.isEmpty ? "" : "\n// Guessed: \(guesses.joined(separator: ", ")). Try 0…1 if it finds nothing.")
  }
}

extension Labels {
  static let coco = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
  ]
}

extension GraphSample {
  func detector(_ plan: Recipe, _ detections: Detections) -> Sample {
    let x = signature.inputs[0], grid = plan.input
    var (input, name) = photoInput(plan)
    let body: String, helper: String
    switch detections {
    case .cells(let output, let classes):
      let row = classes + 5, area = grid.width * grid.height
      input = """
      let rgb = try Tensor(image: photo, width: \(grid.width), height: \(grid.height), mean: 0, std: 1 / 255, layout: .\(grid.layout)).floats
      let bgr = rgb.indices.map { \(grid.planar ? "rgb[(2 - $0 / \(area)) * \(area) + $0 % \(area)]" : "rgb[$0 + 2 - 2 * ($0 % 3)]") }
      let input = try Tensor(bgr, shape: \(x.shape))
      """
      name = "input"
      body = """
      guard let output = result[\(output.literal)] else { throw PredictionError.missingOutput }
      let values = try output.floats
      var boxes = [Box](), start = 0
      for cell in [8, 16, 32] {
        let (rows, columns) = (\(grid.height) / cell, \(grid.width) / cell)
        for row in 0..<rows {
          for column in 0..<columns {
            defer { start += \(row) }
            let scores = values[(start + 5)..<(start + \(row))]
            let best = scores.indices.max { scores[$0] < scores[$1] }!
            let score = values[start + 4] * scores[best]
            guard score > 0.4 else { continue }
            let width = CGFloat(exp(values[start + 2])) / CGFloat(columns)
            let height = CGFloat(exp(values[start + 3])) / CGFloat(rows)
            let x = (CGFloat(column) + CGFloat(values[start])) / CGFloat(columns)
            let y = (CGFloat(row) + CGFloat(values[start + 1])) / CGFloat(rows)
            let area = CGRect(x: x - width / 2, y: y - height / 2, width: width, height: height)
            boxes.append(Box(label: best - start - 5, score: score, area: area))
          }
        }
      }
      return distinct(boxes)
      """
      helper = """


        // Neighboring cells find the same thing. Keep the surest box of each.
        private func distinct(_ boxes: [Box]) -> [Box] {
          boxes.sorted { $0.score > $1.score }.reduce(into: []) { kept, box in
            let repeated = kept.contains { other in
              let shared = other.area.intersection(box.area), both = shared.width * shared.height
              let all = other.area.width * other.area.height + box.area.width * box.area.height - both
              return other.label == box.label && !shared.isNull && both > 0.45 * all
            }
            if !repeated { kept.append(box) }
          }
        }
      """
    case .joints(let across, let down, let count):
      return Sample(summary: "Mark the joints of one \(Detections.skeleton(count: count, hint: source.hint).subject) in a photo.",
                    code: jointsCode(plan, across: across, down: down, count: count), view: photoView(plan), camera: true)
    case .list(let boxes, let classes, let scores):
      body = """
      guard let edges = try result[\(boxes.literal)]?.floats, let labels = try result[\(classes.literal)]?.floats,
            let scores = try result[\(scores.literal)]?.floats else { throw PredictionError.missingOutput }
      return scores.indices.filter { scores[$0] > 0.4 }.map { i in
        // Top, left, bottom and right, each 0…1.
        let edge = edges[(4 * i)..<(4 * i + 4)].map { CGFloat($0) }
        let area = CGRect(x: edge[1], y: edge[0], width: edge[3] - edge[1], height: edge[2] - edge[0])
        return Box(label: Int(labels[i]), score: scores[i], area: area)
      }
      """
      helper = ""
    }
    let code = """
    import CoreGraphics
    import Foundation
    import LiteRTGraph

    enum PredictionError: Error { case missingOutput }

    struct Box: Identifiable, Sendable {
      let id = UUID()
      let label: Int
      let score: Float
      let area: CGRect  // 0…1 of the photo, from the top left
    }

    struct Model: Sendable {
      private let graph: TFLiteModel

    \(initializer.indented(2))

    \(plan.evidence.indented(2))
      func predict(_ photo: CGImage) async throws -> [Box] {
    \(input.indented(4))
        let result = try await graph.run([\(x.name.literal): \(name)]\(signatureArgument))
    \(body.indented(4))
      }\(helper)
    }
    """
    return Sample(summary: "Find the things in a photo and put a box around each.", code: code, view: photoView(plan), camera: true)
  }
}
