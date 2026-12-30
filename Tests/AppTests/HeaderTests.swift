import Foundation
import XCTest
@testable import litert_app

final class HeaderTests: XCTestCase {
  func testDynamicAndPerChannel() throws {
    var data = Data(count: 352)
    func write<T: FixedWidthInteger>(_ x: T, _ pos: Int) {
      withUnsafeBytes(of: x.littleEndian) { data.replaceSubrange(pos..<(pos + $0.count), with: $0) }
    }
    func words(_ pos: Int, _ values: Int32...) {
      for (i, value) in values.enumerated() { write(value, pos + 4 * i) }
    }
    func table(_ pos: Int, _ offsets: UInt16...) {
      let size = 4 + offsets.count * 2
      write(Int32(size), pos)
      write(UInt16(size), pos - size)
      write(offsets.max()! + 4, pos - size + 2)
      for (i, offset) in offsets.enumerated() { write(offset, pos - size + 4 + i * 2) }
    }
    words(0, 24)
    data.replaceSubrange(4..<8, with: "TFL3".utf8)
    table(24, 4, 0, 8)
    words(28, 3, 8)
    words(40, 1, 20)
    table(64, 4, 8, 12)
    words(68, 12, 16, 20)
    words(80, 1, 60, 1, 0, 1, 0)
    table(144, 4, 8, 0, 12, 16, 0, 0, 20)
    words(148, 20, 9, 40, 72, 16)
    words(168, 2, 1, 3, 2, -1, 3)
    words(196, 1, 120)
    table(232, 0, 0, 4, 8, 0, 0, 12)
    words(236, 20, 44, 1)
    words(256, 3)
    write(Float(0.25).bitPattern, 260)
    write(Float(0.5).bitPattern, 264)
    write(Float(1).bitPattern, 268)
    words(284, 3)
    write(Int64(-2), 288)
    write(Int64(0), 296)
    write(Int64(2), 304)
    let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: path) }
    try data.write(to: path)
    let header = try HeaderReader(bytes: Ranges(path)).read()
    let x = try XCTUnwrap(header.primary.inputs.first)
    XCTAssertEqual(x.name, "x")
    XCTAssertEqual(x.shape, [-1, 3])
    XCTAssertEqual(x.scales, [0.25, 0.5, 1])
    XCTAssertEqual(x.zeros, [-2, 0, 2])
    XCTAssertEqual(x.axis, 1)
    XCTAssertThrowsError(try header.entry)
    words(184, 1)
    words(256, 1)
    words(284, 1)
    try data.write(to: path)
    let port = try HeaderReader(bytes: Ranges(path)).read().entry.inputs[0]
    XCTAssertEqual(port.scales, [0.25])
    XCTAssertEqual(port.zeros, [-2])
    XCTAssertEqual(port.type, "int8")
    for broken in [data.prefix(67), data.prefix(230), Data("not a model file".utf8), Data()] {
      try broken.write(to: path)
      XCTAssertThrowsError(try HeaderReader(bytes: Ranges(path)).read()) {
        XCTAssertTrue($0.localizedDescription.contains("TFLite"))
      }
    }
  }
}
