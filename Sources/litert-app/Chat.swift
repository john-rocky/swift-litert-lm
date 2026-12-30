import Foundation
import LiteRTFoundation

extension Source {
  var bundledFile: String {
    """
    guard let file = Bundle.main.url(forResource: "Weights", withExtension: \((asset.name as NSString).pathExtension.literal)) else {
          throw CocoaError(.fileNoSuchFile)
        }
    """
  }

  func chatSample(bundled: Bool) throws -> Sample {
    guard !["text-to-speech", "automatic-speech-recognition", "feature-extraction", "sentence-similarity"].contains(task),
          !["whisper", "parakeet", "kokoro"].contains(where: hint.contains) else {
      throw Problem("\(asset.name) is not a chat model. If the page also has a .tflite file, choose it with --file.")
    }
    let checked = LiteRTModel.allCases.first {
      $0.huggingFaceRepo == link?.id && $0.fileName == asset.name && $0.revision == revision
    }
    let sees = !bundled && checked?.defaultModalities.contains(.vision) == true
    let load: String
    if bundled {
      load = """
      \(bundledFile)
          chat = try await LiteRTChat(modelFileURL: file, modalities: [])
      """
    } else if let checked {
      load = """
      chat = try await LiteRTChat(.\(checked.rawValue), onDownloadProgress: { update in
            Task { @MainActor in self.progress = update.fraction }
          })
      """
    } else {
      load = """
      chat = try await LiteRTChat(
            huggingFaceRepo: \(link!.id.literal),
            fileName: \(asset.name.literal),
            revision: \(revision.literal),
            onDownloadProgress: { update in
              Task { @MainActor in self.progress = update.fraction }
            })
      """
    }
    let code = """
    import Foundation
    import LiteRTFoundation
    import Observation

    struct Turn: Identifiable {
      let id = UUID()
      let question: String\(sees ? "\n  let photo: Data?" : "")
      var answer = ""
    }

    @MainActor @Observable
    final class Model {
      private var chat: LiteRTChat?
      \(bundled ? "" : "private(set) var progress = 0.0\n  ")private(set) var answering = false
      private(set) var turns = [Turn]()
      var error: String?
      var ready: Bool { chat != nil }

      func load() async throws {
        \(load)
      }

      func send(_ question: String\(sees ? ", photo: Data?" : "")) async {
        guard let chat, !answering else { return }
        answering = true
        defer { answering = false }
        turns.append(Turn(question: question\(sees ? ", photo: photo" : "")))
        do {
          for try await token in chat.stream(question\(sees ? ", image: photo" : "")) {
            turns[turns.count - 1].answer += token
          }
        } catch {
          if !(error is CancellationError) { self.error = error.localizedDescription }
          // A stopped answer cannot be continued, so the next question starts a new chat.
          try? await chat.reset()
        }
      }

      func stop() {
        try? chat?.cancel()
      }
    }
    """
    let shown = """


                  if let data = turn.photo, let image = UIImage(data: data) {
                    Image(uiImage: image).resizable().scaledToFit()
                      .frame(maxHeight: 180).clipShape(.rect(cornerRadius: 14))
                  }
    """
    let picker = """


            let attached = photo != nil
            PhotosPicker(selection: $selection, matching: .images) {
              Image(systemName: attached ? "photo.fill" : "photo")
            }
            .accessibilityLabel(attached ? "Change the photo" : "Add a photo")
    """
    let attach = """


      // Upright and at most 1024 pixels a side.
      private func attach() async {
        guard let data = try? await selection?.loadTransferable(type: Data.self),
              let image = UIImage(data: data) else { return }
        let scale = min(1, 1024 / max(image.size.width, image.size.height))
        let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        photo = UIGraphicsImageRenderer(size: size, format: format).jpegData(withCompressionQuality: 0.9) { _ in
          image.draw(in: CGRect(origin: .zero, size: size))
        }
      }
    """
    let view = """
    \(sees ? "import PhotosUI\n" : "")import SwiftUI

    struct ContentView: View {
      @State private var model = Model()
      @State private var question = ""\(sees ? "\n  @State private var selection: PhotosPickerItem?\n  @State private var photo: Data?" : "")

      var body: some View {
        VStack {
          if let error = model.error {
            Text(error).foregroundStyle(.red)
          } else if !model.ready {
            \(bundled ? #"ProgressView("Opening model")"# : #"ProgressView("Loading model", value: model.progress)"#)
          }
          ScrollView {
            LazyVStack(alignment: .leading, spacing: 16) {
              ForEach(model.turns) { turn in
                VStack(alignment: .trailing) {\(sees ? shown.dropFirst() : "")
                  Text(turn.question)
                    .padding(12).background(.tint.opacity(0.15), in: .rect(cornerRadius: 14))
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
                Text(turn.answer.isEmpty ? "…" : turn.answer).textSelection(.enabled)
              }
            }
          }
          .defaultScrollAnchor(.bottom)
          HStack {\(sees ? picker.dropFirst() : "")
            TextField("Message", text: $question, axis: .vertical)
              .textFieldStyle(.roundedBorder)
            if model.answering {
              Button("Stop") { model.stop() }
            } else {
              Button("Send", action: send).disabled(!model.ready || question.isEmpty)
            }
          }
        }
        .padding()
        .task {
          do { try await model.load() }
          catch { model.error = error.localizedDescription }
        }\(sees ? "\n    .task(id: selection) { await attach() }" : "")
      }

      private func send() {
        let prompt = question\(sees ? ", picture = photo" : "")
        question = ""\(sees ? "\n    (photo, selection) = (nil, nil)" : "")
        model.error = nil
        Task { await model.send(prompt\(sees ? ", photo: picture" : "")) }
      }\(sees ? attach : "")
    }
    """
    return Sample(summary: sees ? "Chat on this phone, also about a photo. Tap Stop to interrupt an answer."
                    : "Chat on this phone. Tap Stop to interrupt an answer.", code: code, view: view)
  }
}
