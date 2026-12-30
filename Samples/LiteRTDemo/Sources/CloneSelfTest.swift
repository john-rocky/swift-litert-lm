// LiteRTDemo — read a long text once, then ask about it many times, with `maxTokens` and `LiteRTChat.clone()`.
//
// Launch with LITERT_CLONE=1. Gemma 4 E2B, downloaded from Hugging Face on the first run (2.5 GB).
// Each answer from a clone is compared with the answer of a chat that read the text again.
// Lines are tagged "CL:" for devicectl polling.

import Foundation
import LiteRTFoundation

enum CloneSelfTest {
  static var isRequested: Bool { ProcessInfo.processInfo.environment["LITERT_CLONE"] != nil }

  private static func log(_ message: String) { print("CL: \(message)"); fflush(stdout) }
  private static var megabytes: Int { Int(LiteRTChat.memoryFootprintBytes() / 1_048_576) }

  static func run() async {
    var failed = 0
    func check(_ ok: Bool, _ what: String) {
      log((ok ? "PASS " : "FAIL ") + String(what.replacingOccurrences(of: "\n", with: " ").prefix(200)))
      if !ok { failed += 1 }
    }
    // About 3,100 tokens: longer than the default length, 2,048.
    let names = ["Ada", "Ben", "Cora", "Dan", "Eve", "Finn", "Gus", "Hana", "Ivo", "June"]
    let things = ["a red kite", "two maps", "a tin whistle", "a blue lamp", "an old coin", "a wool hat", "a brass key"]
    let notes = "Read these notes. Reply with OK.\n\n" + (1...170).map {
      "On day \($0), \(names[$0 % 10]) left \(things[$0 % 7]) in locker \(($0 * 37) % 997)."
    }.joined(separator: " ")
    let questions = [3, 60, 121, 168].map { "In which locker was something left on day \($0)? Answer with the number only." }

    do {
      let chat = try await LiteRTChat(
        .gemma4_E2B, modalities: [], maxTokens: 8192, sampler: try SamplerConfig(topK: 1, topP: 1, temperature: 0))
      log("loaded, footprint \(megabytes) MB")
      let start = Date()
      _ = try await chat.respond(notes)
      log(String(format: "read once in %.1f s, footprint %d MB", -start.timeIntervalSinceNow, megabytes))

      var fromClone: [String] = []
      for question in questions {
        let asked = Date()
        fromClone.append(try await chat.clone().respond(question))
        log(String(format: "clone answered in %.1f s, footprint %d MB", -asked.timeIntervalSinceNow, megabytes))
      }

      let one = try chat.clone(), other = try chat.clone(), kept = try chat.clone()
      _ = try await one.respond("My cat is called Miso. Reply with OK.")
      let named = try await one.respond("What is my cat called? One word.")
      check(named.contains("Miso"), "a clone keeps its own turns: \(named)")
      let unnamed = try await other.respond("What is my cat called? If I did not say, answer: unknown.")
      check(!unnamed.contains("Miso"), "another clone does not see them: \(unnamed)")

      try await chat.reset()
      let late = try await kept.respond(questions[2])
      check(late == fromClone[2], "a clone goes on after reset() of the first chat: \(late)")

      for (question, answer) in zip(questions, fromClone) {
        try await chat.reset()
        _ = try await chat.respond(notes)
        let plain = try await chat.respond(question)
        check(plain == answer, "same answer with and without a clone: \(answer) | \(plain)")
      }
    } catch {
      check(false, "threw \(error.localizedDescription)")
    }
    log(failed == 0 ? "DONE all passed, footprint \(megabytes) MB" : "DONE \(failed) failed")
  }
}
