// LiteRTDemo — one loaded model, several chats, with `LiteRTChat.reset()`.
//
// Launch with LITERT_RESET=1 for Gemma 4 E2B, or LITERT_RESET=e4b for Gemma 4 E4B, which is read from
// Hugging Face (3.5 GB on the first run). Uses the image and the audio of fetch-test-assets.sh when they are there.
// Lines are tagged "RT:" for devicectl polling. A turn that throws is logged, and the run goes on.

import Foundation
import LiteRTFoundation

enum ResetSelfTest {
  private static let request = ProcessInfo.processInfo.environment["LITERT_RESET"]
  static var isRequested: Bool { request != nil }

  private static func log(_ message: String) { print("RT: \(message)"); fflush(stdout) }

  private static func turn(_ name: String, _ body: () async throws -> String) async {
    let start = Date()
    var result: String
    do { result = "OK → " + (try await body()) } catch { result = "THREW \(error.localizedDescription)" }
    result = String(result.replacingOccurrences(of: "\n", with: " ").prefix(220))
    log(String(format: "%@ %@ · %.1f s · footprint %.0f MB", name, result, -start.timeIntervalSinceNow,
               Double(LiteRTChat.memoryFootprintBytes()) / 1_048_576))
  }

  static func run() async {
    do {
      let start = Date()
      let chat = request == "e4b"
        ? try await LiteRTChat(
          huggingFaceRepo: "litert-community/gemma-4-E4B-it-litert-lm", fileName: "gemma-4-E4B-it.litertlm", modalities: .all)
        : try await LiteRTChat(.gemma4_E2B, modalities: .all)
      log(String(format: "ready in %.0f s, downloads included", -start.timeIntervalSinceNow))

      await turn("text") { try await chat.respond("Name one primary color. Answer with the color only.") }
      await turn("text, same chat") { try await chat.respond("Which color did you just name? Answer in one short sentence.") }
      await turn("reset, text") { try await chat.reset(); return try await chat.respond("Which color did you just name?") }
      if let audio = Bundle.main.url(forResource: "have_a_wonderful_day", withExtension: "wav") {
        await turn("reset, audio") {
          try await chat.reset()
          return try await chat.respond("Transcribe the spoken words in this audio.", audio: .file(audio))
        }
      }
      if let url = Bundle.main.url(forResource: "apple", withExtension: "png"), let photo = try? Data(contentsOf: url) {
        await turn("reset, photo") {
          try await chat.reset()
          return try await chat.respond("What object is in this image? Answer in one word.", image: photo)
        }
      }
      await turn("reset, text") { try await chat.reset(); return try await chat.respond("Reply with one short sentence about the sea.") }
    } catch { log("FAILED \(error.localizedDescription)") }
    log("DONE")
  }
}
