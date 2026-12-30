import Foundation

struct Grid {
  let width, height, channels: Int
  let planar: Bool
  var layout: String { planar ? "nchw" : "nhwc" }

  init?(_ shape: [Int], input: Bool, hint: String) {
    var dims = shape
    if dims.count == 4, dims.first == 1 { dims.removeFirst() }
    if dims.count == 2, !input { dims.append(1) }
    guard dims.count == 3 else { return nil }
    if input {
      guard dims.first == 3 || dims.last == 3 else { return nil }
      planar = dims.last != 3 || (dims.first == 3 && hint.contains("nchw"))
    } else if dims[0] == 1 || dims[2] == 1 {
      planar = dims[0] == 1
    } else if dims[0] == dims[1] || dims[1] == dims[2] {
      planar = dims[1] == dims[2]
    } else if dims[0] == 3 || dims[2] == 3 {
      planar = dims[0] == 3
    } else {
      planar = hint.contains("nchw") || (!hint.contains("nhwc") && dims[0] < dims[2])
    }
    channels = dims[planar ? 0 : 2]
    height = dims[planar ? 1 : 0]
    width = dims[planar ? 2 : 1]
    guard width > 1, height > 1, max(width, height) <= min(width, height) * 8 else { return nil }
  }
}

enum Scale: String {
  case unit = "0…1", signed = "−1…1", imageNet = "ImageNet", bytes = "0…255", centered = "−0.5…0.5"
  var parameters: String {
    switch self {
    case .unit: return ""
    case .signed: return "mean: 0.5, std: 0.5, "
    case .centered: return "mean: 0.5, std: 1, "
    case .imageNet: return "mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], "
    case .bytes: return "mean: 0, std: 1 / 255, "
    }
  }

  static func range(in text: String) -> Scale? {
    let compact = text.lowercased().filter { !$0.isWhitespace }.replacingOccurrences(of: "−", with: "-")
    func mentions(_ patterns: String...) -> Bool { patterns.contains(where: compact.contains) }
    if mentions("[-1,1]", "[-1.0,1.0]", "-1…1", "-1to1", "/127.5", "-0.5)/0.5", "/255.0*2-1",
                "/255*2-1", "mean=[0.5]*3,std=[0.5]*3", "normalize((0.5,0.5,0.5),(0.5,0.5,0.5)") {
      return .signed
    }
    if mentions("[0,255]", "0…255", "0to255") { return .bytes }
    if mentions("[0,1]", "[0.0,1.0]", "0…1", "0to1", "/255") { return .unit }
    return nil
  }

  static func read(_ card: String, input: GraphPort) -> (Scale, String)? {
    if input.type.hasPrefix("float"), input.normalization.count == 2 {
      let known: [(Scale, Float, Float)] = [(.signed, 127.5, 127.5), (.unit, 0, 255), (.bytes, 0, 1), (.centered, 127.5, 255)]
      if let match = known.first(where: {
        abs($0.1 - input.normalization[0]) < 1 && abs($0.2 - input.normalization[1]) < 0.01 * $0.2 + 0.5
      }) { return (match.0, "model file") }
    }
    let compact = card.lowercased().filter { !$0.isWhitespace }
    if compact.contains("0.485,0.456,0.406") && compact.contains("0.229,0.224,0.225")
        || compact.contains("imagenet-normal") || compact.contains("imagenetmean") {
      return (.imageNet, "page")
    }
    let inputText = card.split(whereSeparator: \.isNewline).filter {
      !$0.lowercased().contains("output")
    }.joined(separator: " ")
    if let scale = range(in: inputText) { return (scale, "page") }
    if input.type == "uint8" && input.scales.isEmpty { return (.bytes, "uint8 pixels") }
    guard let step = input.scales.first, input.scales.allSatisfy({ $0 == step }) else { return nil }
    if input.type == "uint8" && step >= 0.9 { return (.bytes, "quantization") }
    if abs(step - 1 / 255) < 0.0002 { return (.unit, "quantization") }
    if abs(step - 2 / 255) < 0.0002 { return (.signed, "quantization") }
    return nil
  }
}

enum Labels {
  case inline([String]), json(URL), text(URL), none

  static let imageNetNames = URL(string: "https://huggingface.co/datasets/huggingface/label-files/resolve/main/imagenet-1k-id2label.json")!

  // A classifier with 1000 classes and no list of its own almost always has the ImageNet ones.
  static func imageNet(_ source: Source, packed: [String], count: Int) -> Bool {
    count == 1000 && packed.isEmpty && (source.task == "image-classification" || source.card.lowercased().contains("imagenet"))
  }

  static func find(_ source: Source, packed: [String], count: Int) -> Labels {
    if packed.count == count { return .inline(packed) }
    let card = source.card
    let pattern = #"(?i)(?:classes|labels|class_names)(?:\s*\(index order\))?\s*[:=]\s*[`\[]([^`\]]+)[`\]]"#
    if let match = try? NSRegularExpression(pattern: pattern).firstMatch(in: card, range: NSRange(card.startIndex..., in: card)),
       let range = Range(match.range(at: 1), in: card) {
      let names = card[range].split(separator: ",").map {
        $0.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'")))
      }
      if names.count == count { return .inline(names) }
    }
    if card.contains("huggingface/label-files") && card.contains("imagenet-1k-id2label.json") { return .json(imageNetNames) }
    if let range = card.range(of: #"https://raw\.githubusercontent\.com/[^\s`]+(?:categories|labels)[^\s`]*\.txt"#,
                              options: .regularExpression), let url = URL(string: String(card[range])) {
      return .text(url)
    }
    for file in source.siblings {
      let name = file.name.lowercased()
      if name.hasSuffix("id2label.json") { return .json(source.base.appendingPathComponent(file.name)) }
      if name.hasSuffix(".txt") && (name.contains("label") || name.contains("classes")) {
        return .text(source.base.appendingPathComponent(file.name))
      }
    }
    if imageNet(source, packed: packed, count: count) { return .json(imageNetNames) }
    return .none
  }
}

extension GraphPort {
  var imageCompatible: Bool {
    guard shape.allSatisfy({ $0 > 0 }) else { return false }
    if type == "float32" || type == "float16" { return scales.isEmpty }
    guard type == "uint8" || type == "int8", scales.allSatisfy({ $0.isFinite && $0 >= 1e-12 }),
          zeros.allSatisfy({ (-128...255).contains($0) }) else { return false }
    if scales.isEmpty { return type == "uint8" }
    if scales.count == 1 { return true }
    return shape.indices.contains(axis) && scales.count == shape[axis] && scales.count == zeros.count
  }

  var channelStride: Int { shape.dropFirst(axis + 1).reduce(1, *) }
}

struct Recipe {
  enum Kind: String { case picture, matte, map, parts, classes, boxes, points }
  let kind: Kind
  let input: Grid
  let output: Grid?
  let scale: Scale
  let outputScale: Scale
  /// The page says to stretch the output to its range and turn it round, as for dark strokes on white paper.
  let inverted: Bool
  let labels: Labels
  let evidence: String
  let crop: Double?
  /// How much larger the result is, for a model that has to see the photo at its own size.
  let enlarges: Int?
  let detections: Detections?

  init?(_ signature: Signature, source: Source, packed: [String]) {
    guard signature.inputs.count == 1, signature.outputs.count == 1 else { return nil }
    let x = signature.inputs[0], y = signature.outputs[0]
    let hint = source.hint, card = source.card.lowercased()
    func mentions(_ words: String...) -> Bool { words.contains(where: hint.contains) }
    guard !mentions("yolo", "object-detection", "keypoint", "pose", "feature-extraction", "embedding",
                    "encoder", "dehazeformer", "image-to-3d", "gaze", "detector", "rtdetr", "face_landmark"),
          x.imageCompatible, y.imageCompatible,
          let grid = Grid(x.shape, input: true, hint: card) else { return nil }
    input = grid
    detections = nil
    let fallback: Scale
    let count: Int
    if y.shape.count <= 4, y.shape.filter({ $0 > 1 }).count == 1,
       let classes = y.shape.max(), (2...100000).contains(classes) {
      kind = .classes
      count = classes
      output = nil
      fallback = .imageNet
    } else if let result = Grid(y.shape, input: false, hint: card), min(result.width, result.height) >= 32 {
      output = result
      count = result.channels
      if count == 1 && mentions("sketch", "edges", "line-art") {
        kind = .picture
        fallback = .unit
      } else if count == 1 {
        if mentions("matte", "matt", "modnet", "cutout", "portrait", "dis.tflite", "background-removal")
            || card.contains("alpha matte") || (source.task == "image-segmentation" && !mentions("saliency")) {
          kind = .matte
          fallback = mentions("cutout", "dis.tflite") ? .centered : .signed
        } else {
          kind = .map
          fallback = .imageNet
        }
      } else if count == 3 && !mentions("segmentation") && packed.count != 3 {
        kind = .picture
        fallback = mentions("style", "styliz") ? .bytes : .unit
      } else {
        guard count <= 512, mentions("segmentation", "seg", "parsing", "deeplab", "pidnet", "unet")
                || packed.count == count || card.contains("class logits") else { return nil }
        kind = .parts
        fallback = mentions("deeplab", "mediapipe") ? .signed : .imageNet
      }
    } else { return nil }
    if kind == .classes && card.contains("crop") {
      crop = card.contains("s = 256") && grid.width == 224 ? 224.0 / 256 : 1
    } else { crop = nil }
    let restores = mentions("resolution", "esrgan", "edsr", "upscal", "denois", "deblur", "nafnet", "restor", "sharpen")
      || ["super-resolution", "super resolution", "denoising", "deblurring"].contains(where: card.contains)
    if kind == .picture, restores, let output, output.width % grid.width == 0, output.height % grid.height == 0,
       output.width / grid.width == output.height / grid.height {
      enlarges = output.width / grid.width
    } else { enlarges = nil }
    labels = Labels.find(source, packed: packed, count: count)
    let read = Scale.read(source.card, input: x)
    scale = read?.0 ?? fallback
    let outputText = card.split(whereSeparator: \.isNewline).filter { $0.contains("output") }.joined(separator: " ")
    let statedOutput = Scale.range(in: outputText)
    outputScale = statedOutput ?? (scale == .bytes && y.type.hasPrefix("float") ? .bytes : .unit)
    inverted = kind == .picture && count == 1 && card.contains("invert")
    var facts = "\(x.type) \(x.shape) \(grid.layout.uppercased()) → \(y.type) \(y.shape)"
    if let output, output.channels > 1 { facts += " " + output.layout.uppercased() }
    for (side, port) in [("input", x), ("output", y)] {
      if port.scales.count > 1 { facts += ", \(side) quantized along axis \(port.axis)" }
      else if let step = port.scales.first { facts += ", \(side) scale \(step), zero \(port.zeros.first ?? 0)" }
    }
    if enlarges != nil { facts += ", runs on tiles of the photo" }
    if inverted { facts += ", inverted output from page" }
    if let read { facts += ", \(read.0.rawValue) from \(read.1)" }
    var guesses = [String]()
    if read == nil { guesses.append("\(fallback.rawValue) input") }
    if kind == .picture && !inverted {
      if let statedOutput { facts += ", \(statedOutput.rawValue) output from page" }
      else { guesses.append("\(outputScale.rawValue) output") }
    }
    if kind == .map { guesses.append("stretch the map to its range") }
    if kind == .matte && !card.contains("alpha") { guesses.append("foreground alpha") }
    if kind == .classes && !card.contains("logits") { guesses.append("class scores") }
    if kind == .classes, case .json(Labels.imageNetNames) = labels, !card.contains("label-files") { guesses.append("ImageNet class names") }
    if kind == .parts && !card.contains("argmax") { guesses.append("largest score per pixel") }
    let advice = read == nil ? " Try \(fallback == .unit ? "−1…1" : "0…1") if the result looks flat." : ""
    evidence = "// Read: \(facts)." + (guesses.isEmpty ? "" : "\n// Guessed: \(guesses.joined(separator: ", ")).\(advice)")
  }
}
