import Foundation

/// A model that fills a hole in a photo.
struct Eraser {
  enum Form {
    /// One input: the mask in the first plane, then the photo with the hole cut out (MI-GAN).
    case joined(input: String)
    /// The photo and the mask as two inputs (LaMa).
    case separate(photo: GraphPort, mask: GraphPort, planar: Bool)
  }
  let form: Form
  let width, height: Int
  let output: GraphPort
  let planarOutput: Bool

  init?(_ signature: Signature, source: Source) {
    let hint = source.hint, card = source.card.lowercased()
    guard signature.outputs.count == 1, let y = signature.outputs.first, y.type == "float32",
          signature.inputs.allSatisfy({ $0.type == "float32" }),
          ["inpaint", "object-removal", "eraser", "migan", "mi-gan", "lama"].contains(where: hint.contains),
          let out = Grid(y.shape, input: false, hint: card), out.channels == 3 else { return nil }
    let (w, h) = (out.width, out.height)
    (width, height, output, planarOutput) = (w, h, y, out.planar)
    let (plane, image) = ([1, 1, h, w], [1, 3, h, w])
    if signature.inputs.count == 1, let x = signature.inputs.first, x.shape == [1, 4, h, w],
       hint.contains("migan") || hint.contains("mi-gan") {
      form = .joined(input: x.name)
    } else if signature.inputs.count == 2,
              let photo = signature.inputs.first(where: { $0.shape == image || $0.shape == [1, h, w, 3] }),
              let mask = signature.inputs.first(where: { $0.shape == plane || $0.shape == [1, h, w, 1] }) {
      form = .separate(photo: photo, mask: mask, planar: photo.shape == image)
    } else { return nil }
  }

  var evidence: String {
    let size = "\(width) x \(height)"
    switch form {
    case .joined: return "// Read: mask and photo in one input of \(size), −1…1 → photo, −1…1."
    case .separate: return "// Read: photo and mask of \(size) → photo.\n// Guessed: 0…1 for all of them, and 1 in the mask for what goes."
    }
  }
}

extension GraphSample {
  func eraser(_ plan: Eraser) -> Sample {
    let (w, h) = (plan.width, plan.height)
    let input: String, feeds: String, layout: String, colors: String
    switch plan.form {
    case .joined(let name):
      layout = "nchw"
      input = """
      let keep = hole.map { Float($0 ? 0 : 1) }
      let known = pixels.indices.map { (pixels[$0] * 2 - 1) * keep[$0 % keep.count] }
      let input = try Tensor(keep.map { $0 - 0.5 } + known, shape: [1, 4, \(h), \(w)])
      """
      feeds = "\(name.literal): input"
      colors = "output.floats.map { ($0 + 1) / 2 }"
    case .separate(let photo, let mask, let planar):
      layout = planar ? "nchw" : "nhwc"
      input = """
      let image = try Tensor(pixels, shape: \(photo.shape))
      let mask = try Tensor(hole.map { Float($0 ? 1 : 0) }, shape: \(mask.shape))
      """
      feeds = "\(photo.name.literal): image, \(mask.name.literal): mask"
      colors = "output.floats"
    }
    let code = """
    import CoreGraphics
    import LiteRTGraph

    enum PredictionError: Error { case missingOutput }

    struct Model: Sendable {
      private let graph: TFLiteModel

    \(initializer.indented(2))

    \(plan.evidence.indented(2))
      /// Fills `marked` with what could be behind it. `marked` is in pixels of the photo, from the top left.
      func predict(_ photo: CGImage, without marked: CGPath) async throws -> CGImage {
        let full = CGRect(x: 0, y: 0, width: photo.width, height: photo.height)
        let spot = marked.boundingBox.intersection(full)
        guard !spot.isEmpty else { return photo }

        // The model sees the marked spot with as much again around it. The rest of the photo stays as it is.
        let side = max(\(max(w, h)), (2 * max(spot.width, spot.height)).rounded(.up))
        let size = CGSize(width: min(side, full.width), height: min(side, full.height))
        let x = min(max(0, spot.midX - size.width / 2), full.width - size.width).rounded(.down)
        let y = min(max(0, spot.midY - size.height / 2), full.height - size.height).rounded(.down)
        let part = CGRect(origin: CGPoint(x: x, y: y), size: size)

        guard let seen = photo.cropping(to: part), let gray = CGContext(
          data: nil, width: \(w), height: \(h), bitsPerComponent: 8, bytesPerRow: \(w),
          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { throw PredictionError.missingOutput }
        gray.scaleBy(x: \(w) / size.width, y: -\(h) / size.height)
        gray.translateBy(x: -x, y: -y - size.height)
        gray.setFillColor(gray: 1, alpha: 1)
        gray.addPath(marked)
        gray.fillPath()
        let hole = UnsafeRawBufferPointer(start: gray.data, count: \(w * h)).map { $0 > 127 }

        let pixels = try Tensor(image: seen, width: \(w), height: \(h), layout: .\(layout)).floats
    \(input.indented(4))
        let result = try await graph.run([\(feeds)]\(signatureArgument))
        guard let output = result[\(plan.output.name.literal)], let soft = gray.makeImage() else {
          throw PredictionError.missingOutput
        }
        let filled = try Tensor(\(colors), shape: \(plan.output.shape)).cgImage(layout: .\(plan.planarOutput ? "nchw" : "nhwc"))

        guard let canvas = CGContext(
          data: nil, width: photo.width, height: photo.height, bitsPerComponent: 8, bytesPerRow: 0,
          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { throw PredictionError.missingOutput }
        canvas.draw(photo, in: full)
        let place = CGRect(x: x, y: full.height - part.maxY, width: size.width, height: size.height)
        canvas.clip(to: place, mask: soft)
        canvas.draw(filled, in: place)
        return canvas.makeImage()!
      }
    }
    """
    return Sample(summary: "Rub over a small thing in a photo and it is gone.", code: code, view: eraserView, camera: true)
  }

  private var eraserView: String {
    """
    import PhotosUI
    import SwiftUI
    import UIKit

    struct ContentView: View {
      \(progressState)@State private var model: Model?
      @State private var selection: PhotosPickerItem?
      @State private var camera = false
      @State private var busy = false
      @State private var message = ""
      @State private var photos = [UIImage]()  // the first is the original, the last is on the screen
      @State private var line = [CGPoint]()
      private let brush: CGFloat = 32

      var body: some View {
        VStack(spacing: 16) {
          if let photo = photos.last {
            Image(uiImage: photo)
              .resizable()
              .scaledToFit()
              .overlay {
                GeometryReader { shown in
                  ZStack {
                    Color.clear.contentShape(Rectangle())
                    Path { $0.addLines(line) }
                      .stroke(.red, style: StrokeStyle(lineWidth: brush, lineCap: .round, lineJoin: .round))
                      .opacity(busy ? 0.25 : 0.5)
                  }
                  .gesture(
                    DragGesture(minimumDistance: 0)
                      .onChanged { if !busy { line.append($0.location) } }
                      .onEnded { _ in Task { await erase(shownWidth: shown.size.width) } }
                  )
                }
              }
              .clipped()
            Text("Rub over a small thing, or draw a circle around it.").foregroundStyle(.secondary)
            HStack {
              Button("Undo", systemImage: "arrow.uturn.backward") { photos.removeLast() }
                .disabled(photos.count < 2 || busy)
              let image = Image(uiImage: photo)
              ShareLink(item: image, preview: SharePreview("Photo", image: image))
            }
          }
          if !message.isEmpty {
            Text(message).foregroundStyle(.red)
          } else if model == nil {
            \(progress)
          }
          HStack {
            PhotosPicker("Choose photo", selection: $selection, matching: .images)
            if UIImagePickerController.isSourceTypeAvailable(.camera) {
              Button("Take photo") { camera = true }
            }
          }
          .buttonStyle(.bordered)
          .disabled(model == nil || busy)
        }
        .padding()
        .sheet(isPresented: $camera) {
          Camera { open($0) }
        }
        .task {
          do {
            model = try await Model\(arguments)
          } catch { message = error.localizedDescription }
        }
        .task(id: selection) {
          guard let selection else { return }
          do {
            guard let data = try await selection.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else { throw CocoaError(.fileReadCorruptFile) }
            try Task.checkCancellation()
            open(image)
          } catch { message = error.localizedDescription }
        }
      }

      private func open(_ source: UIImage) {
        let format = UIGraphicsImageRendererFormat()
        format.scale = min(1, 2048 / max(source.size.width, source.size.height))
        message = ""
        photos = [UIGraphicsImageRenderer(size: source.size, format: format).image { _ in
          source.draw(in: CGRect(origin: .zero, size: source.size))
        }]
      }

      private func erase(shownWidth: CGFloat) async {
        guard let model, let photo = photos.last?.cgImage, !busy, let start = line.first, let end = line.last else { return }
        busy = true
        defer {
          busy = false
          line = []
        }
        let scale = CGFloat(photo.width) / shownWidth
        let path = CGMutablePath()
        path.addLines(between: line.map { CGPoint(x: $0.x * scale, y: $0.y * scale) })
        var marked = path.copy(strokingWithWidth: brush * scale, lineCap: .round, lineJoin: .round, miterLimit: 1)
        // A line that ends where it began takes everything inside it.
        if line.count > 8, hypot(end.x - start.x, end.y - start.y) < 1.5 * brush { marked = marked.union(path) }
        do {
          let result = try await model.predict(photo, without: marked)
          withAnimation { photos.append(UIImage(cgImage: result)) }
          message = ""
        } catch { message = error.localizedDescription }
      }
    }

    \(camera)
    """
  }
}
