import Foundation

extension Labels {
  var declaration: String {
    switch self {
    case .inline(let labels):
      let rows = stride(from: 0, to: labels.count, by: 5).map { i in
        labels.dropFirst(i).prefix(5).map(\.literal).joined(separator: ", ")
      }
      return "private let labels = [\n    " + rows.joined(separator: ",\n    ") + "\n  ]\n  "
    case .none: return ""
    case .text, .json: return "@State private var labels = [String]()\n  "
    }
  }

  var loading: String {
    let url: URL, parse: String
    switch self {
    case .json(let file):
      url = file
      parse = """
      let names = try JSONDecoder().decode([String: String].self, from: data)
      labels = (0..<names.count).map { names[String($0)] ?? "Class \\($0)" }
      """
    case .text(let file):
      url = file
      let line = file.lastPathComponent.contains("categories_places") ?
        #"String($0.prefix { $0 != " " }.dropFirst(3)).replacingOccurrences(of: "_", with: " ")"# : "String($0)"
      parse = """
      labels = String(decoding: data, as: UTF8.self).split(whereSeparator: \\.isNewline).map {
        \(line)
      }
      """
    default: return ""
    }
    return """


      private func loadLabels() async throws {
        let folder = try FileManager.default.url(
          for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let file = folder.appending(path: "labels")
        if !FileManager.default.fileExists(atPath: file.path) {
          let url = URL(string: \(url.absoluteString.literal))!
          let (data, response) = try await URLSession.shared.data(from: url)
          guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
          try data.write(to: file, options: .atomic)
        }
        let data = try Data(contentsOf: file)
    \(parse.indented(4))
      }
    """
  }
}

extension GraphSample {
  var camera: String {
    """
    private struct Camera: UIViewControllerRepresentable {
      let receive: @MainActor (UIImage) -> Void

      func makeCoordinator() -> Coordinator { Coordinator(receive) }

      func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
      }

      func updateUIViewController(_ picker: UIImagePickerController, context: Context) {}

      @MainActor
      final class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let receive: @MainActor (UIImage) -> Void
        init(_ receive: @escaping @MainActor (UIImage) -> Void) { self.receive = receive }

        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
          picker.dismiss(animated: true)
          if let image = info[.originalImage] as? UIImage { receive(image) }
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
          picker.dismiss(animated: true)
        }
      }
    }
    """
  }

  func photoView(_ plan: Recipe) -> String {
    let classes = plan.kind == .classes
    let labels: Labels = classes || plan.kind == .parts || plan.kind == .boxes ? plan.labels : .none
    let state: String, preview: String, predict: String
    if classes {
      state = "@State private var best = [(index: Int, score: Float)]()"
      let title = labels.declaration.isEmpty ? #""Class \(item.index)""# :
        #"labels.indices.contains(item.index) ? labels[item.index] : "Class \(item.index)""#
      preview = """
      Image(uiImage: photo).resizable().scaledToFit()
      ForEach(best, id: \\.index) { item in
        let title = \(title)
        ProgressView(value: item.score) {
          Text(title)
        } currentValueLabel: {
          Text(item.score, format: .percent.precision(.fractionLength(1)))
        }
      }
      """
      predict = """
      best = []
      best = try await model.predict(image)
      """
    } else if plan.kind == .points, case .joints(_, _, let count) = plan.detections {
      state = "@State private var joints = [Joint]()"
      preview = jointsPreview(count: count)
      predict = """
      joints = []
      joints = try await model.predict(image)
      """
    } else if plan.kind == .boxes {
      state = "@State private var boxes = [Box]()"
      let title = labels.declaration.isEmpty ? #""Class \(box.label)""# :
        #"labels.indices.contains(box.label) ? labels[box.label] : "Class \(box.label)""#
      preview = """
      Image(uiImage: photo)
        .resizable()
        .scaledToFit()
        .overlay {
          GeometryReader { photo in
            ForEach(boxes) { box in
              let title = \(title)
              Rectangle()
                .stroke(.yellow, lineWidth: 2)
                .overlay(alignment: .topLeading) {
                  Text("\\(title) \\(Int(box.score * 100))%")
                    .font(.caption).foregroundStyle(.black)
                    .padding(.horizontal, 4).background(.yellow).fixedSize()
                }
                .frame(width: box.area.width * photo.size.width, height: box.area.height * photo.size.height)
                .offset(x: box.area.minX * photo.size.width, y: box.area.minY * photo.size.height)
            }
          }
        }
        .clipped()
      if !busy { Text("\\(boxes.count) found").foregroundStyle(.secondary) }
      """
      predict = """
      boxes = []
      boxes = try await model.predict(image)
      """
    } else {
      state = """
      @State private var result: UIImage?
      @State private var split = 0.5
      """
      var legend = ""
      if !labels.declaration.isEmpty {
        legend = """


          ScrollView(.horizontal) {
            HStack {
              ForEach(labels.indices.prefix(\(plan.output!.channels)), id: \\.self) { i in
                let rgb = Model.color(i)
                Circle()
                  .fill(Color(red: Double(rgb[0]), green: Double(rgb[1]), blue: Double(rgb[2])))
                  .frame(width: 14, height: 14)
                Text(labels[i])
              }
            }
          }
        """
      }
      preview = """
      Image(uiImage: photo)
        .resizable()
        .scaledToFit()
        .overlay {
          if let result {
            Image(uiImage: result)
              .resizable()
              .mask {
                GeometryReader { area in
                  Rectangle().frame(width: area.size.width * split)
                }
              }
          }
        }
      if let result {
        Slider(value: $split).accessibilityLabel("Show result")
        let image = Image(uiImage: result)
        ShareLink(item: image, preview: SharePreview("Result", image: image))\(legend)
      }
      """
      predict = """
      result = nil
      let prediction = try await model.predict(image)
      \(plan.enlarges == nil ? """
      result = UIGraphicsImageRenderer(size: size, format: format).image { context in
        \(plan.kind == .parts ? "context.cgContext.interpolationQuality = .none\n  " : "")UIImage(cgImage: prediction).draw(in: CGRect(origin: .zero, size: size))
      }
      """ : "result = UIImage(cgImage: prediction)")
      """
    }
    var prepare = """
    let size = source.size
    let bounds = CGRect(origin: .zero, size: size)
    """
    if let crop = plan.crop {
      prepare = """
      let side = min(source.size.width, source.size.height)\(crop == 1 ? "" : " * \(crop)")
      let size = CGSize(width: side, height: side)
      let origin = CGPoint(x: (side - source.size.width) / 2, y: (side - source.size.height) / 2)
      let bounds = CGRect(origin: origin, size: source.size)
      """
    }
    return """
    import PhotosUI
    import SwiftUI
    import UIKit

    struct ContentView: View {
      \(labels.declaration)\(progressState)@State private var model: Model?
      @State private var selection: PhotosPickerItem?
      @State private var camera = false
      @State private var busy = false
      @State private var message = ""
      @State private var photo: UIImage?
    \(state.indented(2))

      var body: some View {
        VStack(spacing: 16) {
          if let photo {
    \(preview.indented(8))
          }
          if !message.isEmpty {
            Text(message).foregroundStyle(.red)
          } else if model == nil {
            \(progress)
          } else if busy {
            ProgressView("Processing")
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
          Camera { image in Task { await process(image) } }
        }
        .task {
          do {
            model = try await Model\(arguments)\(labels.loading.isEmpty ? "" : "\n        try await loadLabels()")
          } catch { message = error.localizedDescription }
        }
        .task(id: selection) {
          guard let selection else { return }
          do {
            guard let data = try await selection.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else { throw CocoaError(.fileReadCorruptFile) }
            try Task.checkCancellation()
            await process(image)
          } catch { message = error.localizedDescription }
        }
      }

      private func process(_ source: UIImage) async {
        guard let model else { return }
        busy = true
        defer { busy = false }
        message = ""
    \(prepare.indented(4))
        let format = UIGraphicsImageRendererFormat()
        format.scale = min(1, \(plan.enlarges.map { 2048 / $0 } ?? 2048) / max(size.width, size.height))
        let upright = UIGraphicsImageRenderer(size: size, format: format).image { _ in
          source.draw(in: bounds)
        }
        photo = upright
        guard let image = upright.cgImage else { return }
        do {
    \(predict.indented(6))
        } catch { message = error.localizedDescription }
      }\(labels.loading)
    }

    \(camera)
    """
  }
}
