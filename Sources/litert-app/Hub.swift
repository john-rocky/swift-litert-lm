import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import LiteRTFoundation

struct Problem: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}

extension String {
  var literal: String { String(reflecting: self) }
  var oneLine: String { split(whereSeparator: \.isNewline).joined(separator: " ") }
}

struct Link {
  let id: String
  let revision: String
  let file: String?
  var page: URL { URL(string: "https://huggingface.co")!.appendingPathComponent(id) }
  var gated: Problem { Problem("Cannot open \(page). Check the name. If the model is private or asks for permission first, download the file yourself and pass its path.") }

  init(_ source: String) throws {
    let bad = Problem("Use owner/model, a Hugging Face URL or an existing local model file.")
    var parts = source.components(separatedBy: "/")
    if let url = URL(string: source), url.scheme != nil {
      guard url.scheme == "https", ["huggingface.co", "hf.co"].contains(url.host) else { throw bad }
      parts = url.pathComponents.dropFirst().map { $0 }
    }
    guard parts.count >= 2, parts.allSatisfy(Self.safe),
          parts.prefix(2).allSatisfy({ $0.range(of: "^[a-zA-Z0-9._-]+$", options: .regularExpression) != nil })
    else { throw bad }
    id = parts.prefix(2).joined(separator: "/")
    if parts.count == 2 {
      revision = "main"
      file = nil
    } else {
      guard parts.count >= 4, ["resolve", "blob", "tree"].contains(parts[2]),
            parts[2] == "tree" || parts.count > 4 else { throw bad }
      revision = parts[3]
      file = parts[2] == "tree" ? nil : parts.dropFirst(4).joined(separator: "/")
    }
  }

  static func safe(_ part: String) -> Bool {
    !part.isEmpty && part != "." && part != ".." && !part.contains("/") &&
      part.rangeOfCharacter(from: .controlCharacters) == nil
  }

  func load(pick: String?) async throws -> Source {
    let api = URL(string: "https://huggingface.co")!
      .appendingPathComponent("api/models/\(id)/revision/\(revision)").appending(queryItems: [
        URLQueryItem(name: "blobs", value: "true")
      ])
    let data = try await fetch(api)
    let choice = try select(data, pick: pick)
    let readme = choice.base.appendingPathComponent("README.md")
    let card = try? await fetch(readme)
    return choice.withCard(card.map { String(decoding: $0, as: UTF8.self) } ?? "")
  }

  func fetch(_ url: URL) async throws -> Data {
    let (data, response) = try await URLSession.shared.data(from: url)
    let status = (response as? HTTPURLResponse)?.statusCode
    guard status == 200 else {
      if status == 401 || status == 403 { throw gated }
      if status == 429 { throw Problem("Hugging Face asks to slow down, try again in a few minutes.") }
      throw Problem("Cannot read the model page, check \(page) and the revision.")
    }
    return data
  }

  // The package names the file and commit that it checks on iPhones.
  private var known: LiteRTModel? {
    revision == "main" ? LiteRTModel.allCases.first { $0.huggingFaceRepo == id } : nil
  }

  func select(_ api: Data, pick: String? = nil, announce: (String) -> Void = { print($0) }) throws -> Source {
    guard let json = try JSONSerialization.jsonObject(with: api) as? [String: Any] else {
      throw Problem("No model metadata found, check \(page).")
    }
    if json["private"] as? Bool == true || json["gated"] as? Bool == true || json["gated"] is String {
      throw gated
    }
    let siblings = (json["siblings"] as? [[String: Any]] ?? []).compactMap(Asset.init)
    // A page can hold a helper too, such as a face finder. The file with a word of the page's name goes first.
    let words = id.lowercased().components(separatedBy: "/").last!.components(separatedBy: CharacterSet.alphanumerics.inverted)
      .filter { $0.count > 3 && $0 != "litert" }
    func helper(_ asset: Asset) -> Bool { !words.contains { asset.name.lowercased().contains($0) } }
    let all = siblings.filter(\.isModel).sorted { $0.rank < $1.rank }, portable = all.filter(\.portable)
    let files = portable.filter { !helper($0) } + portable.filter(helper) + all.filter { !$0.portable }
    let selected: Asset
    let reason: String
    if let name = pick ?? file {
      guard let match = files.first(where: { $0.name == name }) else {
        throw Problem("No \(name.oneLine) model on \(page), pass --file with its full relative path.")
      }
      selected = match
      reason = "requested"
    } else if let known, let match = files.first(where: { $0.name == known.fileName }) {
      selected = match
      reason = "checked on iPhone"
    } else {
      guard let first = files.first else {
        throw Problem("No .tflite or .litertlm file on \(page), try a local export.")
      }
      selected = first
      reason = first.name != all.first?.name ? "named like the page" : first.gpuHalf ? "portable GPU fp16" : "smallest portable model"
    }
    guard selected.portable else {
      throw Problem("\(selected.name) targets another device, choose a general export with --file.")
    }
    if files.count > 1 {
      announce("Using \(selected.description) (\(reason))")
      for other in files where other.name != selected.name { announce("  \(other.description)") }
    }
    let card = json["cardData"] as? [String: Any]
    let licence = card?["license_name"] as? String ?? card?["license"] as? String ?? (card?["license"] as? [String])?.joined(separator: ", ")
    let tags = json["tags"] as? [String] ?? []
    let checked = known.flatMap { $0.fileName == selected.name ? $0.revision : nil }
    let ref = checked ?? json["sha"] as? String ?? revision
    guard Self.safe(ref) else { throw Problem("Invalid revision, check \(page).") }
    return Source(asset: selected, link: self, revision: ref,
                  licence: licence ?? tags.first { $0.hasPrefix("license:") }.map { String($0.dropFirst(8)) },
                  task: json["pipeline_tag"] as? String ?? "", siblings: siblings)
  }
}

struct Asset {
  let name: String
  let size: Int?
  var description: String { "\(name) (\(size.map { "\($0) bytes" } ?? "size unknown"))" }
  var chat: Bool { name.lowercased().hasSuffix(".litertlm") }
  var isModel: Bool { chat || name.lowercased().hasSuffix(".tflite") }
  var portable: Bool {
    let pattern = #"(?i)(^|[._/\-])(google[._-]tensor|tensor[._-]g\d|mediatek|qualcomm|mt\d{4}|sm\d{4}|sa\d{4}|qcs\d|web[.\-_]|intel|npu|coreai|edgetpu|hexagon|qnn|snapdragon|exynos|ane[.\-_])"#
    return name.range(of: pattern, options: .regularExpression) == nil
  }
  var gpuHalf: Bool {
    let lower = name.lowercased()
    return lower.contains("gpu") && lower.contains("fp16")
  }
  var rank: (Int, Int, Int, String) { (portable ? 0 : 1, gpuHalf ? 0 : 1, size ?? .max, name) }

  init(_ name: String, size: Int?) {
    self.name = name
    self.size = size
  }

  init?(_ row: [String: Any]) {
    guard let name = row["rfilename"] as? String,
          name.components(separatedBy: "/").allSatisfy(Link.safe) else { return nil }
    self.init(name, size: row["size"] as? Int ?? (row["lfs"] as? [String: Any])?["size"] as? Int)
  }
}

struct Source {
  let asset: Asset
  var local: URL?
  var link: Link?
  var revision = "main"
  var licence: String?
  var task = ""
  var siblings: [Asset] = []
  var card = ""
  var base: URL { link!.page.appendingPathComponent("resolve/\(revision)") }
  var url: URL { local ?? base.appendingPathComponent(asset.name) }
  var hint: String { [asset.name, link?.id ?? "", task].joined(separator: " ").lowercased() }

  func withCard(_ text: String) -> Source {
    var copy = self
    copy.card = text
    return copy
  }

  static func resolve(_ input: String, pick: String?) async throws -> Source {
    let url = if let file = URL(string: input), file.isFileURL {
      file
    } else {
      URL(fileURLWithPath: (input as NSString).expandingTildeInPath)
    }
    if FileManager.default.fileExists(atPath: url.path) {
      let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
      let asset = Asset(url.lastPathComponent, size: size)
      guard asset.isModel, (size ?? 0) > 0, asset.portable, pick == nil else {
        throw Problem("For a local model pass one nonempty portable .tflite or .litertlm file without --file.")
      }
      return Source(asset: asset, local: url)
    }
    return try await Link(input).load(pick: pick)
  }
}
