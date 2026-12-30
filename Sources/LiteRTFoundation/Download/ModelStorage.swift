import Foundation
import LiteRTLM

/// Downloaded models and the runtime caches attributable to them.
public struct ModelStorage: Sendable {
  public struct Entry: Sendable {
    public let name: String
    /// The final destination, even when only a partial download exists.
    public let url: URL
    /// Includes partial data and download notes, excluding resume bitmaps.
    public let modelBytes: Int64
    /// Only current, unambiguous caches are reclaimable with this entry.
    public let cacheBytes: Int64
    /// At least one file has staging data or a resume bitmap.
    public let isPartial: Bool
    fileprivate let files: Set<File>
  }

  private let modelsDirectory: URL
  private let cachesDirectory: URL
  private let protectedModelURLs: [URL]
  private var fm: FileManager { .default }

  /// `protectedModelURLs`: models that must stay, with their caches. They are not listed and never deleted.
  public init(
    modelsDirectory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("LiteRTModels", isDirectory: true),
    cachesDirectory: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0],
    protectedModelURLs: [URL] = []
  ) {
    self.modelsDirectory = modelsDirectory
    self.cachesDirectory = cachesDirectory
    self.protectedModelURLs = protectedModelURLs
  }

  /// Lists each language file, speech folder and graph repository once.
  public func models() throws -> [Entry] {
    let groups = try groups()
    let caches = try ownedCaches(groups)
    return unprotected(groups).map { group in
      Entry(
        name: group.name, url: group.url,
        modelBytes: group.files.reduce(0) { $0 + $1.bytes },
        cacheBytes: caches[group.url, default: []].reduce(0) { $0 + $1.bytes },
        isPartial: group.files.contains { $0.unfinished }, files: Set(group.files))
    }.sorted { $0.name < $1.name }
  }

  /// Requires an idle process and an unchanged listing.
  public func delete(_ entry: Entry) throws {
    try ModelUse.whileIdle {
      let all = try groups()
      guard let group = unprotected(all).first(where: { $0.url == entry.url }), Set(group.files) == entry.files else {
        throw NSError(domain: "ModelStorage", code: 2, userInfo: [
          NSLocalizedDescriptionKey: "\(entry.name) changed or disappeared. Refresh the model list before deleting."
        ])
      }
      for cache in try ownedCaches(all)[group.url, default: []] { try remove(cache.url) }
      for file in group.files { try remove(file.url) }
      var folders = Set<URL>()
      for file in group.files {
        var parent = file.url.deletingLastPathComponent()
        while parent.path.hasPrefix(modelsDirectory.path + "/") && folders.insert(parent).inserted {
          parent = parent.deletingLastPathComponent()
        }
      }
      // Only remove empty ancestors of files we actually removed.
      for folder in folders.sorted(by: { $0.path.count > $1.path.count }) {
        if rmdir(folder.path) != 0 && errno != ENOTEMPTY {
          throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
      }
    }
  }

  /// Removes superseded versions and abandoned catalog or speech caches.
  public func deleteUnusedCaches() throws {
    try ModelUse.whileIdle {
      let current = Set(try groups().flatMap(\.files).compactMap(\.key))
      let known = Set(current.map(\.name) + LiteRTModel.allCases.map(\.fileName) + Self.speechFiles.values.flatMap { $0 })
      for cache in try unprotectedCaches() where known.contains(cache.key.name) && !current.contains(cache.key) {
        try remove(cache.url)
      }
    }
  }

  // Unlike removeItem, unlink never takes a folder and what is in it.
  private func remove(_ file: URL) throws {
    guard unlink(file.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
  }

  private func ownedCaches(_ groups: [Group]) throws -> [URL: [Cache]] {
    var owners: [Key: [URL]] = [:]
    for group in groups {
      for key in group.files.compactMap(\.key) { owners[key, default: []].append(group.url) }
    }
    var result: [URL: [Cache]] = [:]
    for cache in try unprotectedCaches() {
      guard let matches = owners[cache.key], matches.count == 1 else { continue }
      result[matches[0], default: []].append(cache)
    }
    return result
  }

  private func unprotectedCaches() throws -> [Cache] {
    var protected = Set<Key>()
    var unknown = Set<String>()
    for url in protectedModelURLs {
      if let file = try? File(url.resolvingSymlinksInPath()), file.type == .typeRegular {
        protected.insert(Key(name: url.lastPathComponent, time: file.time, size: file.bytes))
      } else {
        unknown.insert(url.lastPathComponent)
      }
    }
    return try cacheFiles().filter { !protected.contains($0.key) && !unknown.contains($0.key.name) }
  }

  /// Available bytes on the model volume, including before the first download.
  public func freeSpace() throws -> Int64 {
    var url = modelsDirectory
    while !fm.fileExists(atPath: url.path) {
      let parent = url.deletingLastPathComponent()
      guard parent.path != url.path else { throw CocoaError(.fileNoSuchFile) }
      url = parent
    }
    let attributes = try fm.attributesOfFileSystem(forPath: url.path)
    guard let bytes = attributes[.systemFreeSize] as? NSNumber else { throw CocoaError(.fileReadUnknown) }
    return bytes.int64Value
  }

  func hasCurrentCache(for url: URL) throws -> Bool {
    let file = try File(url.resolvingSymlinksInPath())
    guard file.type == .typeRegular else { throw CocoaError(.fileReadUnknown) }
    let key = Key(name: url.lastPathComponent, time: file.time, size: file.bytes)
    return try cacheFiles().contains {
      $0.key == key && $0.bytes > 0 && $0.url.lastPathComponent.hasSuffix("_mldrift_program_cache.bin")
    }
  }

  fileprivate struct Key: Hashable {
    let name: String
    let time: Int64
    let size: Int64
  }

  fileprivate struct File: Hashable, Sendable {
    let url: URL
    let type: FileAttributeType
    let size: Int64
    let modified: Date
    let created: Date?
    let inode: UInt64

    init(_ url: URL) throws {
      let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
      guard let type = attrs[.type] as? FileAttributeType, let size = attrs[.size] as? NSNumber,
        let inode = attrs[.systemFileNumber] as? NSNumber,
        let date = attrs[.modificationDate] as? Date else { throw CocoaError(.fileReadUnknown) }
      self.url = url
      self.type = type
      self.inode = inode.uint64Value
      self.size = size.int64Value
      self.modified = date
      self.created = attrs[.creationDate] as? Date
    }

    var bytes: Int64 { url.pathExtension == "dl-bits" ? 0 : size }
    var time: Int64 { Int64(modified.timeIntervalSince1970.rounded(.down)) }
    var unfinished: Bool { ["partial", "dl-bits"].contains(url.pathExtension) }
    var companion: Bool { unfinished || url.pathExtension == "dl-info" }
    var name: String { (companion ? url.deletingPathExtension() : url).lastPathComponent }
    var key: Key? { companion ? nil : Key(name: name, time: time, size: bytes) }
  }

  private func contents(of directory: URL) throws -> [URL] {
    do {
      guard try File(directory).type == .typeDirectory else { throw POSIXError(.ENOTDIR) }
      // The URL form answers with /private/var for a folder in /var, and no path would match its own folder.
      return try fm.contentsOfDirectory(atPath: directory.path).map { directory.appendingPathComponent($0) }
    } catch CocoaError.fileReadNoSuchFile, CocoaError.fileNoSuchFile { return [] }
  }

  private struct Group {
    let name: String
    let url: URL
    let files: [File]
  }

  // LiteRTAudio depends on this module, so mirror its two download manifests here.
  private static let speechFiles = [
    "Phonon-2.5-English": ["phonon25en_decoder_i8", "phonon25en_encoder_i8", "phonon25en_encoder_f16"]
      .map { $0 + ".tflite" } + ["5", "7.5", "10", "15", "20", "25", "30"].map { "phonon25en_mel_\($0)s.tflite" },
    "parakeet-ultra": ["parakeet_ultra_decoder_i8.tflite", "parakeet_ultra_encoder_30s_i8.tflite",
                       "parakeet_ultra_encoder_30s_f16.tflite", "parakeet_ultra_mel_30s.tflite"]
  ]

  private func groups() throws -> [Group] {
    let items = try contents(of: modelsDirectory).map(File.init)
    let models = items.filter { $0.type == .typeRegular && $0.name.hasSuffix(".litertlm") && $0.name != ".litertlm" }
    var result = Dictionary(grouping: models, by: \.name).map { name, files in
      Group(name: name, url: modelsDirectory.appendingPathComponent(name, isDirectory: false), files: files)
    }
    for owner in items where owner.type == .typeDirectory {
      let name = owner.url.lastPathComponent
      let parts = try contents(of: owner.url).map(File.init)
      if let known = Self.speechFiles[name] {
        let tokenizer = ModelDownloader.recordedSize(of: owner.url.appendingPathComponent("tokenizer.json"))
        let speech = parts.filter {
          $0.type == .typeRegular && (known.contains($0.name)
            || ($0.name == "tokenizer.json" && ($0.unfinished || tokenizer != nil)))
        }
        if !speech.isEmpty { result.append(Group(name: name, url: owner.url, files: speech)) }
      }
      for repo in parts where repo.type == .typeDirectory {
        let files = try downloads(in: repo.url)
        guard files.contains(where: { $0.name.hasSuffix(".tflite") }) else { continue }
        result.append(Group(name: name + "/" + repo.url.lastPathComponent, url: repo.url, files: files))
      }
    }
    return result
  }

  // Hidden groups still own their caches, including those shared with visible groups.
  private func unprotected(_ groups: [Group]) -> [Group] {
    guard !protectedModelURLs.isEmpty else { return groups }
    let paths = Set(protectedModelURLs.map { $0.resolvingSymlinksInPath().path })
    func protected(_ url: URL) -> Bool { paths.contains(url.resolvingSymlinksInPath().path) }
    return groups.filter { group in
      !protected(group.url) && !group.files.contains {
        protected($0.url) || ($0.unfinished && protected($0.url.deletingPathExtension()))
      }
    }
  }

  private func downloads(in folder: URL) throws -> [File] {
    let items = try contents(of: folder).map(File.init)
    let regular = items.filter { $0.type == .typeRegular }
    let notes = regular.filter { $0.url.pathExtension == "dl-info" }
    let names = Set(notes.compactMap { note in
      ModelDownloader.recordedSize(of: note.url.deletingPathExtension()) == nil ? nil : note.name
    })
    let partials = Set(regular.filter {
      $0.url.pathExtension == "dl-bits" && $0.name.hasSuffix(".tflite")
        && ModelDownloader.trackedPartial($0.url.deletingPathExtension())
    }.map(\.name))
    var files = regular.filter { ($0.unfinished ? partials : names).contains($0.name) }
    for subfolder in items where subfolder.type == .typeDirectory {
      files += try downloads(in: subfolder.url)
    }
    return files
  }

  private static let cacheName = try! NSRegularExpression(
    pattern: #"\A(.+\.(?:litertlm|tflite))_(0|[1-9][0-9]*)_(0|[1-9][0-9]*)(?:\.[A-Za-z0-9_-]+\.xnnpack_cache|_mldrift_(?:weight|program)_cache\.bin)\z"#)

  private struct Cache {
    let url: URL
    let bytes: Int64
    let key: Key
  }

  private func cacheFiles() throws -> [Cache] {
    try contents(of: cachesDirectory).compactMap { url in
      let name = url.lastPathComponent as NSString
      let range = NSRange(location: 0, length: name.length)
      guard let match = Self.cacheName.firstMatch(in: name as String, range: range),
        let time = Int64(name.substring(with: match.range(at: 2))),
        let size = Int64(name.substring(with: match.range(at: 3))) else { return nil }
      let file = try File(url)
      guard file.type == .typeRegular else { return nil }
      let key = Key(name: name.substring(with: match.range(at: 1)), time: time, size: size)
      return Cache(url: file.url, bytes: file.bytes, key: key)
    }
  }
}
