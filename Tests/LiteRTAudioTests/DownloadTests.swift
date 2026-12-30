import XCTest
@testable import LiteRTAudio

final class DownloadTests: XCTestCase {
  private func files(_ model: AudioModel, _ backend: AudioBackend) -> [AudioModel.Download] {
    let mel = model.buckets.map { "\(model.filePrefix)_mel_\($0.label)s.tflite" }
    let encoders = model.buckets.map { model.encoderName($0, backend: backend) }
    return model.downloads(["tokenizer.json", "\(model.filePrefix)_decoder_i8.tflite"] + mel + encoders)
  }

  func testParakeetProgressIncludesPartialFile() throws {
    let gpu = files(.parakeetUltra, .gpu)
    XCTAssertEqual(gpu.map(\.bytes), [1_159_960, 17_866_768, 2_896_076, 1_243_832_704])
    XCTAssertEqual(gpu.first?.progress(0).fraction, 0)
    for (a, b) in zip(gpu, gpu.dropFirst()) {
      XCTAssertEqual(a.progress(1).fraction, b.progress(0).fraction)
    }
    let encoder = try XCTUnwrap(gpu.last)
    let small = 1_159_960.0 + 17_866_768 + 2_896_076
    let total = small + 1_243_832_704
    XCTAssertEqual(encoder.progress(0).fraction, small / total)
    XCTAssertEqual(encoder.progress(0.5).fraction, (small + 621_916_352) / total)
    XCTAssertEqual(encoder.progress(1).fraction, 1)
    XCTAssertEqual(files(.parakeetUltra, .cpu(threads: 1)).last?.bytes, 665_458_528)
  }

  func testPhononCountsTheSharedEncoderOnce() {
    let gpu = files(.phonon2_5English, .gpu)
    let sizes: [Double] = [1_159_960, 17_866_768] + Array(repeating: 2_896_076, count: 7) + [1_450_788_816]
    XCTAssertEqual(gpu.map(\.bytes), sizes)
    XCTAssertEqual(gpu.last?.total, sizes.reduce(0, +))
    XCTAssertEqual(gpu.last?.progress(1).fraction, 1)
    XCTAssertEqual(files(.phonon2_5English, .cpu(threads: 1)).last?.bytes, 665_458_528)
  }
}
