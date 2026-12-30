extension TFLiteModel {
  struct ImagePlan {
    let signature: Signature
    let input: Tensor.ImageShape
    let output: Tensor.ImageShape?
  }

  nonisolated func imagePlan(signature name: String?, layout: Tensor.Layout?, imageOutput: Bool) throws -> ImagePlan {
    func layouts(_ port: Port, input: Bool) throws -> [Tensor.ImageShape] {
      let role = input ? "input" : "output"
      guard port.type == .float32 || (!input && port.typeName == "float16") else {
        throw TFLiteError("Expected \(input ? "a float32" : "a floating-point") image \(role), got \(port)")
      }
      let choices = [Tensor.Layout.nhwc, .nchw].compactMap { Tensor.ImageShape(port.shape, layout: $0) }
        .filter { !input || $0.channels == 3 }
      guard !choices.isEmpty else {
        let channels = input ? "three" : "one or three"
        throw TFLiteError("Expected a single image \(role) with \(channels) channels and positive dimensions, got \(port)")
      }
      return choices
    }

    func resolve(_ choices: [Tensor.ImageShape], _ port: Port) throws -> Tensor.ImageShape {
      if choices.count == 1 { return choices[0] }
      guard let choice = choices.first(where: { $0.layout == layout }) else {
        throw TFLiteError("Ambiguous image \(port). Pass layout: .nhwc or .nchw")
      }
      return choice
    }

    var matches: [(Signature, [Tensor.ImageShape], [Tensor.ImageShape]?)] = []
    var errors: [String] = []
    for signature in signatures where name == nil || signature.name == name {
      do {
        try signature.validate()
        guard signature.inputs.count == 1 else { throw TFLiteError("Expected one image input") }
        let inputs = try layouts(signature.inputs[0], input: true)
        if imageOutput && signature.outputs.count != 1 { throw TFLiteError("Expected one image output") }
        let outputs = imageOutput ? try layouts(signature.outputs[0], input: false) : nil
        matches.append((signature, inputs, outputs))
      } catch {
        errors.append("\(signature.name) \(error.localizedDescription)")
      }
    }
    guard let (signature, inputs, outputs) = matches.first else {
      if errors.isEmpty { throw TFLiteError("Unknown signature '\(name ?? "")'. Available \(signatures.map(\.name))") }
      throw TFLiteError(errors.joined(separator: ". "))
    }
    guard matches.count == 1 else {
      throw TFLiteError("Several image signatures fit. Pass signature: with one of \(matches.map { $0.0.name })")
    }
    return try ImagePlan(signature: signature, input: resolve(inputs, signature.inputs[0]),
                         output: outputs.map { try resolve($0, signature.outputs[0]) })
  }
}

#if canImport(CoreGraphics)
import CoreGraphics

extension TFLiteModel {
  private func run(_ photo: CGImage, mean: Float, std: Float, plan: ImagePlan) throws -> [String: Tensor] {
    try Task.checkCancellation()
    let input = plan.signature.inputs[0]
    let pixels = try Tensor(image: photo, width: plan.input.width, height: plan.input.height,
                            mean: mean, std: std, layout: plan.input.layout)
    let tensor = Tensor(shape: input.shape, type: pixels.type, bytes: pixels.bytes)
    return try run([input.name: tensor], signature: plan.signature.name)
  }

  /// Draw a UIImage in UIGraphicsImageRenderer first to bake its orientation into the CGImage.
  public func run(_ photo: CGImage, mean: Float = 0, std: Float = 1, layout: Tensor.Layout? = nil,
                  signature: String? = nil) throws -> [String: Tensor] {
    let plan = try imagePlan(signature: signature, layout: layout, imageOutput: false)
    return try run(photo, mean: mean, std: std, plan: plan)
  }

  /// Draw a UIImage in UIGraphicsImageRenderer first to bake its orientation into the CGImage.
  ///
  /// The photo is stretched to the size the model takes. For a model that sharpens, denoises or enlarges, pass
  /// `tileOverlap`, for example 16: the model then runs on overlapping tiles at the photo's own size.
  public func image(from photo: CGImage, mean: Float = 0, std: Float = 1, layout: Tensor.Layout? = nil,
                    signature: String? = nil, tileOverlap: Int? = nil) throws -> CGImage {
    let plan = try imagePlan(signature: signature, layout: layout, imageOutput: true)
    if let tileOverlap {
      let pixels = try Tensor.rgba(photo, width: photo.width, height: photo.height)
      return try image(rgba: pixels, width: photo.width, height: photo.height, overlap: tileOverlap,
                       mean: mean, std: std, plan: plan).cgImage()
    }
    let result = try run(photo, mean: mean, std: std, plan: plan)
    let name = plan.signature.outputs[0].name
    guard let tensor = result[name], let outputLayout = plan.output?.layout else {
      throw TFLiteError("Missing image output '\(name)'")
    }
    return try tensor.cgImage(layout: outputLayout)
  }
}
#endif
