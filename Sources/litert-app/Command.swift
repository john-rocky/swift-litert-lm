import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

@main
struct Command {
  static let usage = "swift run litert-app MODEL FOLDER [--file NAME] [--package PATH] [--bundle] [--no-check]"

  static func main() async {
    do {
      var args = CommandLine.arguments.dropFirst()
      if args.contains("--help") { print(usage); return }
      var file: String?, package: String?, values = [String]()
      var bundle = false, check = true
      while let arg = args.popFirst() {
        switch arg {
        case "--file", "--package":
          guard let value = args.popFirst(), !value.hasPrefix("--") else { throw Problem(usage) }
          if arg == "--file" { file = value } else { package = value }
        case "--bundle": bundle = true
        case "--no-check": check = false
        default:
          guard !arg.hasPrefix("--") else { throw Problem(usage) }
          values.append(arg)
        }
      }
      guard values.count == 2 else { throw Problem(usage) }
      let project = try Project(values[1], package: package, bundle: bundle)
      let source = try await Source.resolve(values[0], pick: file)
      try await project.generate(source, check: check)
      print("Open \(project.folder.path)/\(project.name).xcodeproj, choose your team and press Run.")
    } catch {
      FileHandle.standardError.write(Data((error.localizedDescription.oneLine + "\n").utf8))
      exit(1)
    }
  }
}

extension Project {
  func generate(_ source: Source, check: Bool) async throws {
    let bundled = bundle || source.local != nil
    let sample: Sample
    if source.asset.chat {
      sample = try source.chatSample(bundled: bundled)
      let url = try await source.materialize(needed: bundled)
      defer { if source.local == nil, let url { try? FileManager.default.removeItem(at: url) } }
      try write(source: source, sample: sample, model: url)
    } else {
      let ranges = try Ranges(source.url, expected: source.asset.size)
      let header = try HeaderReader(bytes: ranges).read()
      let signature = try header.entry
      let eraser = Eraser(signature, source: source)
      let plan = Recipe(detector: signature, source: source, packed: header.labels)
        ?? Recipe(signature, source: source, packed: header.labels)
      var graph = GraphSample(source: source, signature: signature, bundled: bundled)
      #if os(macOS)
      let verify = check
      #else
      let verify = false
      #endif
      let url = try await source.materialize(needed: bundled || verify)
      defer { if source.local == nil, let url { try? FileManager.default.removeItem(at: url) } }
      #if os(macOS)
      if verify, let url {
        graph.compute = try await graph.checked(url, plan: plan)
      }
      #endif
      sample = try eraser.map(graph.eraser) ?? plan.map(graph.picture) ?? graph.wrapper()
      try write(source: source, sample: sample, model: bundled ? url : nil)
    }
    print(sample.summary)
  }
}

extension Source {
  func materialize(needed: Bool) async throws -> URL? {
    guard needed else { return nil }
    if let local { return local }
    let (path, response) = try await URLSession.shared.download(from: url)
    guard (response as? HTTPURLResponse)?.statusCode == 200,
          let bytes = try path.resourceValues(forKeys: [.fileSizeKey]).fileSize,
          bytes > 0, asset.size == nil || asset.size == bytes else {
      try? FileManager.default.removeItem(at: path)
      throw Problem("Incomplete model download, check \(link!.page) and try again.")
    }
    return path
  }
}
