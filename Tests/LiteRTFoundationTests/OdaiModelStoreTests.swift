#if canImport(CryptoKit)
import XCTest
@testable import LiteRTFoundation

final class OdaiModelStoreTests: XCTestCase {
  private struct Download: ModelFileDownloading {
    var offline = false

    func downloadArtifact(from url: URL, to destination: URL, expectedBytes: Int64?,
                          onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws {
      if offline { throw URLError(.notConnectedToInternet) }
      try Data("abc".utf8).write(to: destination)
      try Data().write(to: destination.appendingPathExtension("dl-info"))
    }
  }

  func testNoteCleanupLeavesDirectoriesAlone() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let store = OdaiModelStore(directory: root, downloader: Download(offline: true))
    defer { try? FileManager.default.removeItem(at: root) }
    let note = root.appendingPathComponent("model.new.dl-info")
    try FileManager.default.createDirectory(at: note, withIntermediateDirectories: true)
    let keep = note.appendingPathComponent("keep")
    try Data().write(to: keep)
    let ref = OdaiModelStore.Ref(file: "model", sourceURL: URL(string: "https://example.invalid/model")!,
                                 sha256: String(repeating: "0", count: 64))
    try Data().write(to: root.appendingPathComponent("model.new"))
    do {
      _ = try await store.ensure(ref)
      XCTFail()
    } catch URLError.notConnectedToInternet {}
    XCTAssertTrue(FileManager.default.fileExists(atPath: keep.path))
    try await store.evict(ref)
    XCTAssertTrue(FileManager.default.fileExists(atPath: keep.path))
  }

  func testNoteRemovedOnPromotionRejectionAndEviction() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let store = OdaiModelStore(directory: root, downloader: Download())
    defer { try? FileManager.default.removeItem(at: root) }
    let note = root.appendingPathComponent("model.new.dl-info")
    let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    for (size, sha) in [(4, digest), (3, String(repeating: "0", count: 64)), (3, digest)] {
      let ref = OdaiModelStore.Ref(file: "model", sourceURL: URL(string: "http://127.0.0.1/model")!,
                                   sha256: sha, sizeBytes: Int64(size))
      do {
        _ = try await store.ensure(ref)
        XCTAssertEqual(size, 3)
        XCTAssertEqual(sha, digest)
      } catch {
        XCTAssertTrue(size != 3 || sha != digest)
      }
      XCTAssertFalse(FileManager.default.fileExists(atPath: note.path))
      try Data().write(to: note)
      try await store.evict(ref)
      XCTAssertFalse(FileManager.default.fileExists(atPath: note.path))
    }
  }
}
#endif
