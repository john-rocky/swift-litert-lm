import Foundation
import XCTest
@testable import LiteRTFoundation

final class ModelStorageTests: XCTestCase {
  private let fm = FileManager.default
  private let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  private var models: URL { root.appendingPathComponent("models") }
  private var caches: URL { root.appendingPathComponent("caches") }
  private var storage: ModelStorage { ModelStorage(modelsDirectory: models, cachesDirectory: caches) }

  override func tearDownWithError() throws {
    if fm.fileExists(atPath: root.path) { try fm.removeItem(at: root) }
  }

  @discardableResult
  private func write(_ base: URL, _ name: String, _ size: Int = 1) throws -> URL {
    let url = base.appendingPathComponent(name)
    try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(count: size).write(to: url)
    if ["litertlm", "tflite"].contains(url.pathExtension) {
      try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 123.75)], ofItemAtPath: url.path)
    }
    return url
  }

  @discardableResult
  private func download(_ name: String, _ size: Int) throws -> Int64 {
    let file = try write(models, name, size)
    let attrs = try fm.attributesOfItem(atPath: file.path)
    let inode = try XCTUnwrap(attrs[.systemFileNumber] as? NSNumber)
    let data = try JSONSerialization.data(withJSONObject: [
      "inode": inode, "source": ["address": "fixture", "size": size], "done": []
    ])
    try data.write(to: file.appendingPathExtension("dl-info"))
    return Int64(data.count)
  }

  func testEmptyAndFreeSpace() throws {
    XCTAssertTrue(try storage.models().isEmpty)
    XCTAssertGreaterThan(try storage.freeSpace(), 0)
    try storage.deleteUnusedCaches()
    XCTAssertFalse(fm.fileExists(atPath: root.path))
  }

  func testVersionsAndExactMatches() throws {
    let name = "my_v2.0_9.litertlm"
    let file = try write(models, name, 5)
    let live = ["\(name)_123_5.0.xnnpack_cache", "\(name)_123_5_mldrift_weight_cache.bin",
                "\(name)_123_5_mldrift_program_cache.bin"]
    let stale = ["\(name)_122_5.llm_prefill.xnnpack_cache", "\(name)_123_6_mldrift_weight_cache.bin"]
    let other = ["gone.litertlm_123_5_mldrift_program_cache.bin", "\(name)_123_5..xnnpack_cache", "\(name)_a_5.0.xnnpack_cache",
                 "\(name)_123_5_mldrift_weight_cache.bin.bak", "\(name)_123_5_mldrift_other_cache.bin",
                 "notes.txt_123_5.0.xnnpack_cache", "\(name)_123_5.1.more.xnnpack_cache",
                 "\(name)_123_5_mldrift_program_cache.bin\n", "\(name)_1_+5.0.xnnpack_cache",
                 "\(name)_1_999999999999999999999.0.xnnpack_cache", "unrelated.bin"]
    for cache in live + stale + other { try write(caches, cache, 2) }
    let entry = try XCTUnwrap(storage.models().first)
    XCTAssertEqual(entry.name, name)
    XCTAssertEqual(entry.url, file)
    XCTAssertEqual(entry.modelBytes, 5)
    XCTAssertEqual(entry.cacheBytes, 6)
    XCTAssertFalse(entry.isPartial)
    XCTAssertTrue(try storage.hasCurrentCache(for: file))
    try storage.deleteUnusedCaches()
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: caches.path)), Set(live + other))
    try write(models, name, 6)
    XCTAssertFalse(try storage.hasCurrentCache(for: file))
    try storage.deleteUnusedCaches()
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: caches.path)), Set(other))
  }

  func testDeleteIncludesPartialsWithoutPrefixMatches() throws {
    let name = "test.litertlm"
    let neighbor = "test.litertlm-extra.litertlm"
    let keep = [neighbor, name + ".backup", name + ".partial.old", "notes.partial"]
    for item in keep { try write(models, item) }
    try write(models, name, 5)
    try write(models, name + ".partial", 7)
    try write(models, name + ".dl-bits")
    try write(caches, "\(name)_122_5.vision.xnnpack_cache")
    try write(caches, "\(name)_123_5_mldrift_program_cache.bin")
    let other = "\(neighbor)_123_1_mldrift_weight_cache.bin"
    try write(caches, other)
    let list = try storage.models()
    XCTAssertEqual(list.count, 2)
    let entry = try XCTUnwrap(list.first { $0.name == name })
    XCTAssertTrue(entry.isPartial)
    XCTAssertEqual(entry.modelBytes, 12)
    try storage.deleteUnusedCaches()
    try storage.delete(entry)
    XCTAssertThrowsError(try storage.delete(entry))
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: models.path)), Set(keep))
    XCTAssertEqual(try fm.contentsOfDirectory(atPath: caches.path), [other])
  }

  func testDownloadNotesCountWithoutMarkingFinishedFilesPartial() throws {
    try write(models, "model.litertlm", 8)
    try write(models, "model.litertlm.dl-info", 3)
    let graph = try download("owner/voice/sub/decoder.tflite", 7)
    let tokenizer = try download("owner/voice/tokenizer.json", 4)
    let entries = try storage.models()
    XCTAssertEqual(entries.map(\.name), ["model.litertlm", "owner/voice"])
    XCTAssertEqual(entries.map(\.modelBytes), [11, 11 + graph + tokenizer])
    XCTAssertFalse(entries.contains(where: \.isPartial))
    for entry in entries { try storage.delete(entry) }
    XCTAssertTrue(try fm.contentsOfDirectory(atPath: models.path).isEmpty)
  }

  func testUnfinishedWithoutFinalAndForeignEntry() throws {
    try write(models, "x.litertlm.partial", 3)
    try write(models, "x.litertlm.dl-bits")
    try write(models, "y.litertlm.dl-bits")
    let list = try storage.models()
    XCTAssertEqual(list.map(\.modelBytes), [3, 0])
    XCTAssertTrue(list.allSatisfy(\.isPartial))
    let foreign = ModelStorage(modelsDirectory: root, cachesDirectory: caches)
    for entry in list { XCTAssertThrowsError(try foreign.delete(entry)) }
    XCTAssertEqual(try storage.models().count, 2)
    for entry in list { try storage.delete(entry) }
    XCTAssertTrue(try fm.contentsOfDirectory(atPath: models.path).isEmpty)
  }

  func testSpeechGroupedAndCleanedIndividually() throws {
    let folder = models.appendingPathComponent("parakeet-ultra")
    let note = try download("parakeet-ultra/tokenizer.json", 3)
    try write(folder, "parakeet_ultra_decoder_i8.tflite", 7)
    try write(folder, "parakeet_ultra_encoder_30s_f16.tflite.partial", 9)
    try write(folder, "parakeet_ultra_encoder_30s_f16.tflite.dl-bits")
    try write(models, "Phonon-2.5-English/tokenizer.json.partial")
    try write(models, "other/notes.txt")
    try write(caches, "parakeet_ultra_decoder_i8.tflite_123_7.0.xnnpack_cache", 5)
    try write(caches, "parakeet_ultra_encoder_30s_f16.tflite_123_9_mldrift_program_cache.bin", 2)
    let list = try storage.models()
    XCTAssertEqual(list.count, 2)
    let entry = try XCTUnwrap(list.first { $0.name == "parakeet-ultra" })
    XCTAssertEqual(entry.modelBytes, 19 + note)
    XCTAssertTrue(entry.isPartial)
    XCTAssertEqual(entry.cacheBytes, 5)
    try storage.deleteUnusedCaches()
    XCTAssertEqual(try storage.models().first { $0.name == entry.name }?.cacheBytes, 5)
    try storage.delete(entry)
    XCTAssertFalse(fm.fileExists(atPath: folder.path))
    XCTAssertTrue(try fm.contentsOfDirectory(atPath: caches.path).isEmpty)
    XCTAssertTrue(fm.fileExists(atPath: models.appendingPathComponent("other/notes.txt").path))
  }

  func testLinksDirectoriesAndUnrelatedSpeechFilesSurvive() throws {
    let target = try write(root, "safe")
    let folder = models.appendingPathComponent("Phonon-2.5-English")
    try write(folder, "phonon25en_mel_5s.tflite")
    let foreign = try write(folder, "mel.tflite")
    let tokenizer = try write(folder, "tokenizer.json")
    let note = try write(folder, "keep.txt")
    let nested = try write(caches, "x.litertlm_1_2.0.xnnpack_cache/keep")
    let link = caches.appendingPathComponent("x.litertlm_1_3.0.xnnpack_cache")
    try fm.createSymbolicLink(at: link, withDestinationURL: target)
    try fm.createSymbolicLink(at: models.appendingPathComponent("x.litertlm"), withDestinationURL: target)
    let entries = try storage.models()
    XCTAssertEqual(entries.map(\.name), ["Phonon-2.5-English"])
    try storage.delete(XCTUnwrap(entries.first))
    try storage.deleteUnusedCaches()
    for url in [foreign, tokenizer, note, nested, link, target] { XCTAssertTrue(fm.fileExists(atPath: url.path)) }
  }

  func testActiveUseBlocksBothDeletions() throws {
    let file = try write(models, "test.litertlm")
    let cache = try write(caches, "test.litertlm_111_22.0.xnnpack_cache")
    let entry = try XCTUnwrap(storage.models().first)
    try withExtendedLifetime(ModelUse()) {
      try withExtendedLifetime(ModelUse()) { XCTAssertThrowsError(try storage.delete(entry)) }
      XCTAssertThrowsError(try storage.deleteUnusedCaches())
    }
    XCTAssertTrue(fm.fileExists(atPath: file.path))
    XCTAssertTrue(fm.fileExists(atPath: cache.path))
    try storage.deleteUnusedCaches()
    try storage.delete(entry)
    XCTAssertFalse(fm.fileExists(atPath: file.path))
    XCTAssertFalse(fm.fileExists(atPath: cache.path))
  }

  func testAProtectedModelInsideTheFolderIsNotListed() throws {
    let mine = try write(models, "mine.litertlm", 5)
    try write(models, "other.litertlm", 5)
    let cache = "mine.litertlm_123_5_mldrift_program_cache.bin"
    try write(caches, cache)
    let store = ModelStorage(modelsDirectory: models, cachesDirectory: caches, protectedModelURLs: [mine])
    XCTAssertEqual(try store.models().map(\.name), ["other.litertlm"])
    let entry = try XCTUnwrap(storage.models().first { $0.name == "mine.litertlm" })
    XCTAssertThrowsError(try store.delete(entry))
    try store.deleteUnusedCaches()
    XCTAssertTrue(fm.fileExists(atPath: mine.path))
    XCTAssertEqual(try fm.contentsOfDirectory(atPath: caches.path), [cache])
  }

  func testProtectedEntryURLsKeepFilesAndSharedCaches() throws {
    let name = "parakeet_ultra_decoder_i8.tflite"
    let speech = try write(models, "parakeet-ultra/" + name, 5)
    try download("owner/repo/sub/graph.tflite", 7)
    try write(models, "unfinished.litertlm.partial")
    let entries = try storage.models()
    XCTAssertEqual(entries.count, 3)
    let repo = try XCTUnwrap(entries.first { $0.name == "owner/repo" })
    let link = root.appendingPathComponent("alias")
    try fm.createSymbolicLink(at: link, withDestinationURL: repo.url)
    let urls = entries.map { $0.url == repo.url ? link : URL(fileURLWithPath: $0.url.path, isDirectory: false) }
    let store = ModelStorage(modelsDirectory: models, cachesDirectory: caches, protectedModelURLs: urls)
    let cache = try write(caches, name + "_123_5.0.xnnpack_cache")
    let graphCache = try write(caches, "graph.tflite_123_7.0.xnnpack_cache")
    XCTAssertTrue(try store.models().isEmpty)
    for entry in entries { XCTAssertThrowsError(try store.delete(entry)) }
    try store.deleteUnusedCaches()
    try download("other/repo/" + name, 5)
    try download("other/repo/graph.tflite", 7)
    let other = try XCTUnwrap(store.models().first)
    XCTAssertEqual(other.cacheBytes, 0)
    try store.delete(other)
    for url in [speech, repo.url, cache, graphCache] { XCTAssertTrue(fm.fileExists(atPath: url.path)) }
  }

  func testCleanupProtectsExternalFilesEvenForKnownNames() throws {
    let name = LiteRTModel.gemma4_E2B.fileName
    let external = try write(root, "bundle/" + name, 5)
    let protected = ModelStorage(modelsDirectory: models, cachesDirectory: caches, protectedModelURLs: [external])
    let live = name + "_123_5_mldrift_program_cache.bin"
    let unknown = "elsewhere.tflite_123_4.0.xnnpack_cache"
    for cache in [live, unknown, name + "_122_5.0.xnnpack_cache", "phonon25en_mel_5s.tflite_123_9.0.xnnpack_cache"] {
      try write(caches, cache)
    }
    try protected.deleteUnusedCaches()
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: caches.path)), [live, unknown])
    try write(models, name, 5)
    let entry = try XCTUnwrap(protected.models().first)
    XCTAssertEqual(entry.cacheBytes, 0)
    try protected.delete(entry)
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: caches.path)), [live, unknown])
    try storage.deleteUnusedCaches()
    XCTAssertEqual(try fm.contentsOfDirectory(atPath: caches.path), [unknown])
  }

  func testSameNameNeedsOneMatchingVersion() throws {
    try download("one/repo/a.tflite", 4)
    try download("two/repo/nested/a.tflite", 6)
    let one = "a.tflite_123_4.0.xnnpack_cache"
    let two = "a.tflite_123_6_mldrift_program_cache.bin"
    let stale = "a.tflite_122_6_mldrift_program_cache.bin"
    try write(caches, one, 2)
    try write(caches, two, 3)
    try write(caches, stale, 10)
    let entries = try storage.models()
    XCTAssertEqual(entries.map(\.cacheBytes), [2, 3])
    try storage.delete(XCTUnwrap(entries.first))
    XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: caches.path)), [two, stale])
    try download("three/repo/a.tflite", 6)
    XCTAssertEqual(try storage.models().map(\.cacheBytes), [0, 0])
    try storage.deleteUnusedCaches()
    XCTAssertEqual(try fm.contentsOfDirectory(atPath: caches.path), [two])
    try storage.delete(XCTUnwrap(storage.models().first))
    XCTAssertEqual(try storage.models().map(\.cacheBytes), [3])
  }

  func testGraphPartialRequiresItsOwnResumeRecord() throws {
    let file = try write(models, "owner/repo/sub/model.tflite.partial", 7)
    let bits = file.deletingPathExtension().appendingPathExtension("dl-bits")
    let attrs = try fm.attributesOfItem(atPath: file.path)
    let inode = try XCTUnwrap(attrs[.systemFileNumber] as? NSNumber)
    let record = try JSONSerialization.data(withJSONObject: [
      "inode": inode, "source": ["address": "fixture", "size": 12], "done": [0]
    ])
    XCTAssertTrue(try storage.models().isEmpty)
    try record.write(to: bits)
    let other = try write(models, "owner/repo/sub/other.tflite.partial", 7)
    let stale = other.deletingPathExtension().appendingPathExtension("dl-bits")
    try record.write(to: stale)
    let final = try write(models, "owner/repo/sub/model.tflite", 5)
    let entry = try XCTUnwrap(storage.models().first)
    XCTAssertEqual(entry.name, "owner/repo")
    XCTAssertEqual(entry.modelBytes, 7)
    XCTAssertTrue(entry.isPartial)
    try storage.delete(entry)
    XCTAssertTrue(try storage.models().isEmpty)
    for url in [file, bits] { XCTAssertFalse(fm.fileExists(atPath: url.path)) }
    for url in [other, stale, final] { XCTAssertTrue(fm.fileExists(atPath: url.path)) }
  }

  func testGraphPartialProtectionAndReplacement() throws {
    let file = try write(models, "owner/repo/m.tflite.partial", 0)
    let destination = file.deletingPathExtension()
    let bits = destination.appendingPathExtension("dl-bits")
    let inode = try XCTUnwrap(fm.attributesOfItem(atPath: file.path)[.systemFileNumber] as? NSNumber)
    let source: [String: Any] = ["address": "fixture", "size": 16_777_217, "etag": "\"v1\""]
    for done in [[], [1, 0], [0, 2], [0, 0]] {
      let data = try JSONSerialization.data(withJSONObject: ["inode": inode, "source": source, "done": done])
      try data.write(to: bits)
      if done != [0, 0] { XCTAssertTrue(try storage.models().isEmpty) }
    }
    let note = try download("owner/repo/other.tflite", 4)
    let entry = try XCTUnwrap(storage.models().first)
    XCTAssertTrue(entry.isPartial)
    XCTAssertEqual(entry.modelBytes, 4 + note)
    let protected = ModelStorage(modelsDirectory: models, cachesDirectory: caches, protectedModelURLs: [destination])
    XCTAssertTrue(try protected.models().isEmpty)
    XCTAssertThrowsError(try protected.delete(entry))
    try Data([1]).write(to: file, options: .atomic)
    XCTAssertThrowsError(try storage.delete(entry))
    let current = try XCTUnwrap(storage.models().first)
    XCTAssertFalse(current.isPartial)
    try storage.delete(current)
    for url in [bits, file] { XCTAssertTrue(fm.fileExists(atPath: url.path)) }
  }

  func testUnverifiedNeighborsStayOutsideRepositoryEntry() throws {
    let note = try download("a/b/data/m.tflite", 3)
    try download("a/b/replaced.tflite", 4)
    try Data(count: 4).write(to: models.appendingPathComponent("a/b/replaced.tflite"), options: .atomic)
    try write(models, "a/b/data/m.tflite.partial")
    try write(models, "a/b/bad.tflite")
    try write(models, "a/b/bad.tflite.dl-info")
    let entry = try XCTUnwrap(storage.models().first)
    XCTAssertEqual(entry.modelBytes, 3 + note)
    try storage.delete(entry)
    XCTAssertTrue(try storage.models().isEmpty)
    XCTAssertEqual(Set(try fm.subpathsOfDirectory(atPath: models.appendingPathComponent("a/b").path)),
                   ["data", "data/m.tflite.partial", "replaced.tflite", "replaced.tflite.dl-info",
                    "bad.tflite", "bad.tflite.dl-info"])
  }

  func testStaleEntryMakesNoChanges() throws {
    let file = try write(models, "m.litertlm", 4)
    let cache = try write(caches, "m.litertlm_123_4.0.xnnpack_cache")
    let entry = try XCTUnwrap(storage.models().first)
    try Data(count: 4).write(to: file, options: .atomic)
    try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 123.75)], ofItemAtPath: file.path)
    XCTAssertThrowsError(try storage.delete(entry)) {
      XCTAssertTrue($0.localizedDescription.contains("Refresh"))
    }
    let updated = try XCTUnwrap(storage.models().first)
    let partial = try write(models, "m.litertlm.partial")
    XCTAssertThrowsError(try storage.delete(updated))
    for url in [file, cache, partial] { XCTAssertTrue(fm.fileExists(atPath: url.path)) }
  }

  func testOnlyCurrentNonemptyGPUProgramChangesStage() throws {
    let file = try write(models, "m.litertlm", 4)
    for other in ["m.litertlm_123_4.0.xnnpack_cache", "m.litertlm_123_4_mldrift_weight_cache.bin",
                  "m.litertlm_122_4_mldrift_program_cache.bin", "m.litertlm_123_4_mldrift_program_cache.bin.partial"] {
      try write(caches, other)
    }
    let program = "m.litertlm_123_4_mldrift_program_cache.bin"
    try write(caches, program, 0)
    XCTAssertEqual(ModelLoading.stage(for: file, storage: storage), .preparing)
    XCTAssertEqual(ModelLoading.stage(for: file, backend: .cpu(), storage: storage), .loading)
    try write(caches, program)
    XCTAssertEqual(ModelLoading.stage(for: file, storage: storage), .loading)
    let unreadable = ModelStorage(modelsDirectory: models, cachesDirectory: file)
    XCTAssertEqual(ModelLoading.stage(for: file, storage: unreadable), .loading)
  }

  func testAppFilesAfterEachDeletion() throws {
    let chat = LiteRTModel.gemma4_E2B.fileName
    let other = LiteRTModel.qwen3_0_6B.fileName
    let voice = "parakeet_ultra_decoder_i8.tflite"
    let graph = "vision.tflite"
    let paths = [chat, other, "parakeet-ultra/" + voice, "owner/repo/sub/" + graph]
    let bundled = try write(root, "bundle/local.litertlm")
    let store = ModelStorage(modelsDirectory: models, cachesDirectory: caches, protectedModelURLs: [bundled])
    let old = "caches/\(chat)_122_1_mldrift_program_cache.bin"
    let partial = "models/\(other).partial"
    let keep: Set<String> = [
      "bundle/local.litertlm", "caches/local.litertlm_123_1_mldrift_program_cache.bin",
      "models/owner/repo/private.tflite", "models/vision/classifier.tflite", "models/vision/tokenizer.json",
      "caches/LiteRTModel/vision.tflite_123_1_mldrift_program_cache.bin"
    ]
    for path in keep where path != "bundle/local.litertlm" { try write(root, path) }
    try write(root, old)
    try write(root, partial)
    var expected = keep.union([old, partial])
    var owned: [Set<String>] = []
    for path in paths {
      try download(path, 1)
      let model = "models/" + path
      let cache = "caches/\(URL(fileURLWithPath: path).lastPathComponent)_123_1_mldrift_program_cache.bin"
      try write(root, cache)
      let files: Set<String> = [model, model + ".dl-info", cache]
      owned.append(files)
      expected.formUnion(files)
    }
    func checkFiles() throws {
      let files = try fm.subpathsOfDirectory(atPath: root.path).filter {
        try fm.attributesOfItem(atPath: root.appendingPathComponent($0).path)[.type] as? FileAttributeType == .typeRegular
      }
      XCTAssertEqual(Set(files), expected)
    }
    let entries = try store.models()
    let names = [chat, other, "parakeet-ultra", "owner/repo"]
    XCTAssertEqual(entries.map(\.name), names.sorted())
    XCTAssertEqual(entries.map(\.cacheBytes), [1, 1, 1, 1])
    XCTAssertEqual(entries.filter(\.isPartial).map(\.name), [other])
    try checkFiles()
    try store.deleteUnusedCaches()
    expected.remove(old)
    try checkFiles()
    for (name, files) in zip(names, owned) {
      try store.delete(XCTUnwrap(entries.first { $0.name == name }))
      expected.subtract(files)
      if name == other { expected.remove(partial) }
      try checkFiles()
    }
    XCTAssertTrue(try store.models().isEmpty)
    try store.deleteUnusedCaches()
    try checkFiles()
    XCTAssertEqual(expected, keep)
  }
}
