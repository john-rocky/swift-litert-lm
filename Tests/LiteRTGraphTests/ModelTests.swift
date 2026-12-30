import Foundation
import XCTest
#if canImport(CoreGraphics)
import CoreGraphics
#endif
@testable import LiteRTGraph
#if canImport(LiteRTLM)
import LiteRTLM
#endif
#if canImport(LiteRTTestRuntime)
import CLiteRTGraph
import LiteRTTestRuntime
#endif

private typealias Signature = TFLiteModel.Signature

final class ModelTests: XCTestCase {
  private func port(_ shape: [Int], _ name: String = "image", _ type: Tensor.ElementType = .float32) -> TFLiteModel.Port {
    TFLiteModel.Port(name: name, shape: shape, typeName: type.rawValue)
  }

  private func fake(_ signatures: [Signature]) -> TFLiteModel {
    TFLiteModel(signatures: signatures, placement: .mixed) {
      signature, values in
      var result = values
      result["selected"] = try Tensor(Array(signature.name.utf8), shape: [signature.name.utf8.count])
      return result
    }
  }

  private func bucket(_ length: Int) -> Signature {
    Signature(name: "size\(length)", inputs: [port([2, length, 2]), port([length], "mask", .bool)],
              outputs: [port([length], "scores")])
  }

  func testTypesAndShapes() throws {
    let floats: [Float] = [-1.25, 2, 0, 7]
    let image = try Tensor(floats, shape: [2, 2])
    XCTAssertEqual(try image.floats, floats)
    XCTAssertEqual(image.shape, [2, 2])
    XCTAssertEqual(image.bytes.count, 16)
    XCTAssertEqual(try Tensor([Int32.min], shape: []).int32s, [.min])
    XCTAssertEqual(try Tensor([Int64.max], shape: [1]).int64s, [.max])
    XCTAssertEqual(try Tensor([UInt8.max], shape: [1, 1]).uint8s, [.max])
    XCTAssertEqual(try Tensor([Int8.min], shape: [1]).int8s, [.min])
    XCTAssertEqual(try Tensor([true, false], shape: [2]).bools, [true, false])
    XCTAssertEqual(try Tensor([Float](), shape: [0, 2]).floats, [])
    XCTAssertThrowsError(try image.int32s)
    XCTAssertThrowsError(try Tensor(floats, shape: [3]))
    XCTAssertThrowsError(try Tensor(floats, shape: [-1, -4]))
    XCTAssertThrowsError(try Tensor(floats, shape: [Int.max, 2]))
  }

  func testHalfPrecisionReportsNaNInTheFirstAnswer() async throws {
    let signature = Signature(name: "serve", inputs: [port([1], "x")], outputs: [port([1], "y")])
    func model(half: Bool) -> TFLiteModel {
      TFLiteModel(signatures: [signature], placement: .gpu, halfPrecision: half) { _, inputs in ["y": inputs["x"]!] }
    }
    let broken = ["x": try Tensor([Float.nan], shape: [1])], good = ["x": try Tensor([Float.infinity], shape: [1])]
    let half = model(half: true)
    do {
      _ = try await half.run(broken)
      XCTFail("NaN went through")
    } catch { XCTAssertTrue(error.localizedDescription.contains(".gpu(.float32)")) }
    _ = try await half.run(good)
    _ = try await half.run(broken)
    _ = try await model(half: false).run(broken)
  }

  func testCheckedKeepsTheFastestSettingThatAgrees() async throws {
    let signature = Signature(name: "serve", inputs: [port([3], "x")], outputs: [port([3], "y")])
    let sample = ["x": try Tensor([Float(1), 2, 3], shape: [3])]
    func open(_ answers: [Float: TFLiteModel.Compute], _ compute: TFLiteModel.Compute) throws -> TFLiteModel {
      let factor = answers.first { $0.value == compute }?.key
      return TFLiteModel(signatures: [signature], placement: .gpu) { _, inputs in
        guard let factor else { throw TFLiteError("refused") }
        var values = try inputs["x"]!.floats
        values[0] *= factor
        return ["y": try Tensor(values, shape: [3])]
      }
    }
    func pick(_ answers: [Float: TFLiteModel.Compute]) async throws -> TFLiteModel.Checked {
      try await TFLiteModel.checked(sample: sample, signature: nil, agreement: 0.99, threads: 2) { try open(answers, $0) }
    }
    let cpu = TFLiteModel.Compute.cpu(threads: 2)
    let fast = try await pick([1: cpu, 1.01: .gpu(.float16)])
    XCTAssertEqual(fast.compute, .gpu(.float16))
    XCTAssertLessThan(fast.agreement, 1)
    let exact = try await pick([1: cpu, -9: .gpu(.float16), .nan: .gpu(.float16WithFloat32Sums), 1.001: .gpu(.float32)])
    XCTAssertEqual(exact.compute, .gpu(.float32))
    let none = try await pick([1: cpu, -9: .gpu(.float16)])
    XCTAssertEqual(none.compute, cpu)
    XCTAssertEqual(none.agreement, 1)
    let answer = try await none.model.run(sample)
    XCTAssertEqual(try answer["y"]?.floats, [1, 2, 3])
  }

  func testMetadataAndMismatchMessages() async throws {
    let signature = Signature(name: "serve", inputs: [port([1, 2])], outputs: [port([2], "mask")])
    let model = fake([signature])
    XCTAssertEqual(model.signatures, [signature])
    XCTAssertEqual(model.placement, .mixed)
    let good = try Tensor([Float(1), 2], shape: [1, 2])
    let cases: [([String: Tensor], [String])] = [
      (["pixels": good], ["image", "pixels"]),
      (["image": good, "extra": good], ["image", "extra"]),
      (["image": try Tensor([Int32(1), 2], shape: [1, 2])], ["image", "float32", "int32"]),
      (["image": try Tensor([Float(1), 2], shape: [2, 1])], ["image", "[1, 2]", "[2, 1]"]),
    ]
    for (values, details) in cases {
      do {
        _ = try await model.run(values)
        XCTFail("Accepted invalid input")
      } catch {
        for detail in details { XCTAssertTrue(error.localizedDescription.contains(detail), "\(error)") }
      }
    }
    let output = try await model.run(["image": good])
    XCTAssertEqual(output["image"], good)
  }

  func testOnlyExplicitPaddingCanSelectALargerSignature() async throws {
    let model = fake([bucket(8), bucket(2), bucket(4)])
    let values = try Tensor((1...12).map(Float.init), shape: [2, 3, 2])
    let mask = try Tensor([true, false, true], shape: [3])
    do {
      _ = try await model.run(["image": values, "mask": mask])
      XCTFail("Padded without permission")
    } catch let error as TFLiteError {
      for detail in ["size2", "size4", "size8", "image", "mask", "bool", "[2, 4, 2]"] {
        XCTAssertTrue(error.description.contains(detail))
      }
    }
    let output = try await model.run(["image": values.padded(to: [2, 4, 2]), "mask": mask.padded(to: [4])])
    XCTAssertEqual(try output["selected"]?.uint8s, Array("size4".utf8))
    XCTAssertEqual(output["image"]?.shape, [2, 4, 2])
    XCTAssertEqual(try output["image"]?.floats, [1,2,3,4,5,6,0,0,7,8,9,10,11,12,0,0])
    XCTAssertEqual(try output["mask"]?.bools, [true, false, true, false])
    XCTAssertEqual(try values.floats, (1...12).map(Float.init))
  }

  func testIntegerPaddingAndExactMatch() async throws {
    let model = fake([2, 4].map { length in
      Signature(name: "count\(length)", inputs: [port([length], "ids", .int64)], outputs: [])
    })
    for length in 0...4 {
      let ids = try Tensor([Int64](repeating: .max, count: length), shape: [length])
      let size = length <= 2 ? 2 : 4
      let output = try await model.run(["ids": ids.padded(to: [size])])
      XCTAssertEqual(try output["selected"]?.uint8s, Array("count\(size)".utf8))
      XCTAssertEqual(try output["ids"]?.int64s, (0..<size).map { $0 < length ? Int64.max : 0 })
    }
  }

  func testTiedSignaturesRequireAName() async throws {
    let model = fake(["first", "second"].map { Signature(name: $0, inputs: [port([1])], outputs: []) })
    let input = try Tensor([Float(3)], shape: [1])
    do {
      _ = try await model.run(["image": input])
      XCTFail("Accepted tied signatures")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("first"))
      XCTAssertTrue(error.localizedDescription.contains("second"))
    }
    let output = try await model.run(["image": input], signature: "second")
    XCTAssertEqual(try output["selected"]?.uint8s, Array("second".utf8))
  }

  func testAmbiguityAndNamedRuns() async throws {
    let small = Signature(name: "small", inputs: [port([2, 2])], outputs: [])
    let large = Signature(name: "large", inputs: [port([4, 4])], outputs: [])
    let model = fake([small, large])
    let input = try Tensor([Float(1)], shape: [1, 1])
    for name in [nil, "unknown"] as [String?] {
      do {
        _ = try await model.run(["image": input], signature: name)
        XCTFail("Expected a choice of signatures")
      } catch {
        XCTAssertTrue(error.localizedDescription.contains("small"))
        XCTAssertTrue(error.localizedDescription.contains("large"))
      }
    }
    let exact = try Tensor([Float](repeating: 1, count: 4), shape: [2, 2])
    let named = try await model.run(["image": exact], signature: "small")
    XCTAssertEqual(try named["selected"]?.uint8s, Array("small".utf8))
    do {
      _ = try await model.run(["image": exact], signature: "large")
      XCTFail("A named signature must match exactly")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("Inputs do not match signature 'large'"))
      XCTAssertTrue(error.localizedDescription.contains("[4, 4]"))
      XCTAssertFalse(error.localizedDescription.contains("No exact match"))
    }
  }

  func testTooLongAndInconsistentLengths() async throws {
    let model = fake([bucket(2), bucket(4)])
    for length in [3, 5] {
      let image = try Tensor([Float](repeating: 1, count: 20), shape: [2, 5, 2])
      let mask = try Tensor([Bool](repeating: true, count: length), shape: [length])
      do {
        _ = try await model.run(["image": image, "mask": mask])
        XCTFail("Accepted mismatched lengths")
      } catch { XCTAssertTrue(error.localizedDescription.contains("image")) }
    }
  }

  #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
  func testFloat16StorageAndConversion() throws {
    let values: [Float16] = [-0.0, .leastNonzeroMagnitude, 0.5, .infinity, -.infinity, .nan]
    let tensor = try Tensor(values, shape: [2, 3, 1])
    XCTAssertEqual(tensor.type, .float16)
    XCTAssertEqual(tensor.bytes.count, 12)
    XCTAssertEqual(try tensor.float16s.map(\.bitPattern), values.map(\.bitPattern))
    XCTAssertEqual(try tensor.floats.dropLast(), values.map(Float.init).dropLast())
    XCTAssertTrue(try tensor.floats.last!.isNaN)
    XCTAssertEqual(try tensor.imageBytes().data, Data([0, 0, 128, 255, 0, 0]))
    XCTAssertThrowsError(try Tensor(values, shape: [7]))
    XCTAssertThrowsError(try Tensor([Float(1)], shape: []).float16s)
    XCTAssertEqual(try Tensor([Float16](), shape: [0]).floats, [])
  }
  #endif

  func testImagePortSelection() throws {
    let rgb = port([1, 3, 8, 6])
    let gray = port([1, 4, 5, 1], "matte")
    let matte = Signature(name: "matte", inputs: [rgb], outputs: [gray])
    let scores = Signature(name: "scores", inputs: [port([4, 5, 3])], outputs: [port([10])])
    let model = fake([scores, matte, bucket(2)])
    let plan = try model.imagePlan(signature: nil, layout: nil, imageOutput: true)
    XCTAssertEqual(plan.signature, matte)
    XCTAssertEqual(plan.input.width, 6)
    XCTAssertEqual(plan.input.height, 8)
    XCTAssertEqual(plan.input.layout, .nchw)
    XCTAssertEqual(plan.output?.layout, .nhwc)
    XCTAssertThrowsError(try model.imagePlan(signature: nil, layout: nil, imageOutput: false)) {
      for word in ["signature:", "scores", "matte"] { XCTAssertTrue($0.localizedDescription.contains(word)) }
    }
    let named = try model.imagePlan(signature: "scores", layout: nil, imageOutput: false)
    XCTAssertEqual(named.input.layout, .nhwc)
    XCTAssertEqual(named.input.width, 5)
    XCTAssertThrowsError(try model.imagePlan(signature: "scores", layout: nil, imageOutput: true))
    XCTAssertThrowsError(try model.imagePlan(signature: "missing", layout: nil, imageOutput: false))
    for (inputs, outputs) in [([rgb, port([1], "extra")], [gray]), ([rgb], [gray, rgb]),
                              ([port([1, 0, 4, 3])], [gray]), ([port([2, 8, 6, 3])], [gray]),
                              ([port([1, 8, 6, 3], "raw", .uint8)], [gray]), ([rgb], [port([2, 4, 2])]),
                              ([rgb], [port([4, 5, 1], "codes", .int8)])] {
      let invalid = fake([Signature(name: "invalid", inputs: inputs, outputs: outputs)])
      XCTAssertThrowsError(try invalid.imagePlan(signature: nil, layout: nil, imageOutput: true))
    }
  }

  func testImageLayoutAmbiguityOnEitherPort() throws {
    for shape in [[1, 3, 5, 3], [3, 5, 3]] {
      for input in [true, false] {
        let signature = Signature(name: "photo", inputs: [port(input ? shape : [3, 6, 8])],
                                  outputs: [port(input ? [6, 8, 1] : shape, "mask")])
        let model = fake([signature])
        XCTAssertThrowsError(try model.imagePlan(signature: nil, layout: nil, imageOutput: true)) {
          XCTAssertTrue($0.localizedDescription.contains("layout:"))
        }
        let plan = try model.imagePlan(signature: nil, layout: .nhwc, imageOutput: true)
        XCTAssertEqual(plan.input.layout, input ? .nhwc : .nchw)
        XCTAssertEqual(plan.output?.layout, .nhwc)
        XCTAssertEqual(plan.input.width, input ? 5 : 8)
      }
    }
  }

  #if canImport(CoreGraphics)
  func testPhotoCalls() async throws {
    let photo = try Tensor([Float(0), 0, 0], shape: [1, 1, 3]).cgImage()
    let signature = Signature(name: "serve", inputs: [port([1, 3, 2, 4], "rgb")],
                              outputs: [port([2, 4, 1], "matte")])
    let model = TFLiteModel(signatures: [signature], placement: .cpu) { _, inputs in
      XCTAssertEqual(try inputs["rgb"]?.floats, [Float](repeating: -1, count: 24))
      return ["matte": try Tensor([Float](repeating: 0.5, count: 8), shape: [2, 4, 1])]
    }
    let result = try await model.run(photo, mean: 0.5, std: 0.5)
    XCTAssertEqual(result["matte"]?.shape, [2, 4, 1])
    let matte = try await model.image(from: photo, mean: 0.5, std: 0.5)
    XCTAssertEqual(matte.width, 4)
    XCTAssertEqual(matte.height, 2)
    XCTAssertEqual(matte.bitsPerPixel, 8)
  }
  #endif

  // A model that doubles each pixel: the joined tiles must be the doubled photo, whatever the tiles are.
  func testTiles() async throws {
    let signature = Signature(name: "enlarge", inputs: [port([1, 3, 4, 6], "photo")], outputs: [port([1, 8, 12, 3], "large")])
    let model = TFLiteModel(signatures: [signature], placement: .cpu) { _, inputs in
      let small = try XCTUnwrap(inputs["photo"]).floats
      return ["large": try Tensor((0..<(8 * 12 * 3)).map { i -> Float in
        let row = i / 36 / 2, column = i / 3 % 12 / 2
        return small[i % 3 * 24 + row * 6 + column]
      }, shape: [1, 8, 12, 3])]
    }
    let plan = try model.imagePlan(signature: nil, layout: nil, imageOutput: true)
    for (width, height) in [(6, 4), (17, 9), (3, 2), (7, 4)] {
      let rgba = (0..<(width * height * 4)).map { UInt8($0 * 37 % 256) }
      let large = try await model.image(rgba: rgba, width: width, height: height, overlap: 2, mean: 0, std: 1, plan: plan)
      XCTAssertEqual(large.shape, [2 * height, 2 * width, 3])
      let values = try large.floats
      for i in values.indices {
        let row = i / 3 / (2 * width) / 2, column = i / 3 % (2 * width) / 2
        XCTAssertEqual(values[i], Float(rgba[4 * (row * width + column) + i % 3]) / 255, accuracy: 1e-5)
      }
    }
    for wrong in [-1, 3] {
      do {
        _ = try await model.image(rgba: [0, 0, 0, 0], width: 1, height: 1, overlap: wrong, mean: 0, std: 1, plan: plan)
        XCTFail("Accepted overlap \(wrong)")
      } catch { XCTAssertTrue(error.localizedDescription.contains("tileOverlap")) }
    }
  }

  func testGivenBytes() throws {
    let values = try Tensor([Float(1), 2, 3], shape: [3])
    let slice = (Data([9, 9]) + values.bytes).dropFirst(2)
    XCTAssertEqual(try Tensor(bytes: slice, type: .float32, shape: [1, 3]).floats, [1, 2, 3])
    XCTAssertThrowsError(try Tensor(bytes: slice, type: .float32, shape: [4]))
    XCTAssertThrowsError(try Tensor(bytes: slice, type: .int64, shape: [1, 3]))
  }

  func testUnalignedImageBytes() throws {
    let pixels = try Tensor([Float.nan, 0.5, 1, 0, -1, .infinity], shape: [1, 3, 1, 2])
    let data = (Data([0]) + pixels.bytes).dropFirst()
    let image = Tensor(shape: pixels.shape, type: pixels.type, bytes: data)
    XCTAssertEqual(try image.imageBytes(layout: .nchw).data, Data([0, 255, 0, 128, 0, 255]))
    XCTAssertThrowsError(try Tensor([UInt8(0)], shape: [1, 1, 1]).imageBytes())
  }

  func testImageArithmetic() throws {
    let image = try Tensor(rgba: [255, 0, 128, 255, 0, 255, 0, 255], width: 2, height: 1,
                           mean: [0.5, 0, 0], std: [0.5, 2, 1])
    XCTAssertEqual(image.shape, [1, 1, 2, 3])
    XCTAssertEqual(try image.floats, [1, 0, Float(128) / 255, -1, 0.5, 0])
    XCTAssertEqual(try image.imageBytes().data, Data([255, 0, 128, 0, 128, 0]))
    let gray = try Tensor([Float(-1), 0.5, 2], shape: [1, 3, 1])
    XCTAssertEqual(try gray.imageBytes().data, Data([0, 128, 255]))
    XCTAssertThrowsError(try Tensor(rgba: [1, 2, 3, 4], width: 1, height: 1,
                                    mean: [0, 0, 0], std: [1, 0, 1]))
  }

  func testImageNormalization() throws {
    func pixel(_ mean: [Float], _ std: [Float]) throws -> [Float] {
      try Tensor(rgba: [255, 0, 255, 255], width: 1, height: 1, mean: mean, std: std).floats
    }
    XCTAssertEqual(try pixel([0.5], [0.5]), [1, -1, 1])
    XCTAssertEqual(try pixel([0.5], [1, 2, 0.5]), [0.5, -0.25, 1])
    XCTAssertEqual(try pixel([0, 0.5, 1], [0.5]), [2, -1, 0])
    for values: [Float] in [[], [1, 2], [1, 2, 3, 4], [.nan], [1, .infinity, 1]] {
      XCTAssertThrowsError(try pixel(values, [1]))
      XCTAssertThrowsError(try pixel([0], values))
    }
    XCTAssertThrowsError(try pixel([0], [-1]))
    XCTAssertThrowsError(try pixel([0], [0]))
  }

  func testPaddingEachAxis() throws {
    let input = try Tensor([Int32(1), 2, 3, 4], shape: [2, 2, 1])
    let result = try input.padded(to: [3, 3, 2])
    XCTAssertEqual(try result.int32s, [1,0,2,0,0,0, 3,0,4,0,0,0, 0,0,0,0,0,0])
    XCTAssertEqual(try input.padded(to: input.shape), input)
    XCTAssertThrowsError(try input.padded(to: [1, 3, 2]))
    XCTAssertThrowsError(try input.padded(to: [2, 2]))
    XCTAssertThrowsError(try input.padded(to: [2, 2, -1]))
    let empty = try Tensor([UInt8](), shape: [0, 2])
    XCTAssertEqual(try empty.padded(to: [1, 3]).uint8s, [0, 0, 0])
  }

  func testChannelsFirst() throws {
    let image = try Tensor(rgba: [255, 0, 128, 255, 0, 255, 0, 255], width: 2, height: 1,
                           mean: [0.5, 0, 0], std: [0.5, 2, 1], layout: .nchw)
    XCTAssertEqual(image.shape, [1, 3, 1, 2])
    XCTAssertEqual(try image.floats, [1, -1, 0, 0.5, Float(128) / 255, 0])
    XCTAssertEqual(try image.imageBytes(layout: .nchw).data, Data([255, 0, 128, 0, 128, 0]))
    let ambiguous = try Tensor([Float(1),0,0, 1,0,0, 0,0,1], shape: [3, 1, 3])
    XCTAssertEqual(try ambiguous.imageBytes(layout: .nchw).data, Data([255,255,0, 0,0,0, 0,0,255]))
    XCTAssertNotEqual(try ambiguous.imageBytes().data, try ambiguous.imageBytes(layout: .nchw).data)
  }

  func testUnsupportedSignaturesStayVisible() async throws {
    let half = TFLiteModel.Port(name: "half", shape: [2], typeName: "bfloat16")
    let dynamic = port([1, -1], "samples")
    let signatures = [
      Signature(name: "dynamicIn", inputs: [dynamic], outputs: []),
      Signature(name: "dynamicOut", inputs: [], outputs: [dynamic]),
      Signature(name: "halfIn", inputs: [half], outputs: []),
      Signature(name: "halfOut", inputs: [], outputs: [half]),
      Signature(name: "serve", inputs: [port([2])], outputs: []),
    ]
    let model = fake(signatures)
    XCTAssertEqual(model.signatures, signatures)
    XCTAssertTrue(half.description.contains("bfloat16"))
    XCTAssertEqual(model.signatures[0].inputs[0].shape, [1, -1])
    let input = try Tensor([Float(1), 2], shape: [2])
    let result = try await model.run(["image": input])
    XCTAssertEqual(result["image"], input)
    for signature in signatures.dropLast() {
      do {
        _ = try await model.run([:], signature: signature.name)
        XCTFail("Ran an unsupported signature")
      } catch let error as TFLiteError {
        XCTAssertTrue(error.description.contains(signature.name.hasPrefix("half") ? "bfloat16" : "dynamic"))
      }
    }
  }

  func testByteLimitBeforeAllocation() async throws {
    XCTAssertEqual(try Tensor.ElementType.float32.byteCount([500_000_000]), 2_000_000_000)
    let input = try Tensor([Float(1)], shape: [1])
    XCTAssertThrowsError(try input.padded(to: [500_000_001]))
    XCTAssertThrowsError(try Tensor(rgba: [], width: 200_000_000, height: 1,
                                    mean: [0, 0, 0], std: [1, 1, 1]))
    let huge = port([1_000_000_000])
    for signature in [Signature(name: "big", inputs: [huge], outputs: []),
                      Signature(name: "big", inputs: [], outputs: [huge])] {
      do {
        _ = try await fake([signature]).run([:], signature: "big")
        XCTFail("Accepted an oversized port")
      } catch let error as TFLiteError {
        XCTAssertTrue(error.description.contains("2 GB"))
      }
    }
  }

  func testPlacement() {
    XCTAssertEqual(TFLiteModel.Placement(gpuNodes: 0, total: 5), .cpu)
    XCTAssertEqual(TFLiteModel.Placement(gpuNodes: 2, total: 5), .mixed)
    XCTAssertEqual(TFLiteModel.Placement(gpuNodes: 5, total: 5), .gpu)
  }

  func testDownloadLocations() throws {
    let support = URL(fileURLWithPath: "/support", isDirectory: true)
    let paths = try GraphFile.locations(repository: "org/net", file: "a/b.tflite", revision: "v2", support: support)
    XCTAssertEqual(paths.remote.absoluteString, "https://huggingface.co/org/net/resolve/v2/a/b.tflite")
    XCTAssertEqual(paths.local.path, "/support/LiteRTModels/org/net/a/b.tflite")
    let other = try GraphFile.locations(repository: "org2/net", file: "a/b.tflite", revision: "v2", support: support)
    XCTAssertNotEqual(paths.local, other.local)
    for file in ["../model", "a//b", "/model", ".", ""] {
      XCTAssertThrowsError(try GraphFile.locations(repository: "org/net", file: file, revision: "v2", support: support))
    }
  }

  #if canImport(LiteRTLM)
  func testReservationCoversCompilationAndLifetime() throws {
    func load() throws -> GraphFile {
      let source = GraphFile(url: URL(fileURLWithPath: "model.tflite"))
      XCTAssertThrowsError(try ModelUse.whileIdle {})
      return try source.compile {
        XCTAssertThrowsError(try ModelUse.whileIdle {})
        return $0
      }
    }
    try withExtendedLifetime(load()) {
      XCTAssertThrowsError(try ModelUse.whileIdle {})
    }
    XCTAssertNoThrow(try ModelUse.whileIdle {})
  }
  #endif

  #if canImport(LiteRTTestRuntime)
  private func inputs(_ value: Int32) throws -> [String: Tensor] {
    try ["audio": Tensor([value], shape: []), "args_0": Tensor([Float(2)], shape: [])]
  }

  func testEveryRunNeedsFreshWrites() throws {
    let graph = try GraphCache().open(URL(fileURLWithPath: "model.tflite"), compute: .cpu(threads: 1))
    XCTAssertThrowsError(try graph.run()) {
      XCTAssertTrue($0.localizedDescription.contains("audio"))
      XCTAssertTrue($0.localizedDescription.contains("args_0"))
    }
    for _ in 0..<2 { try graph.write(["audio"], Int32(1)) }
    XCTAssertThrowsError(try graph.run()) { XCTAssertTrue($0.localizedDescription.contains("args_0")) }
    try graph.write(["args_0"], [Float(2)][...])
    XCTAssertThrowsError(try graph.run()) { XCTAssertTrue($0.localizedDescription.contains("audio")) }
    try graph.write(["audio"], Int32(1))
    try graph.write(["args_0"], [Float(2)][...])
    try graph.run()
    XCTAssertThrowsError(try graph.run()) { XCTAssertTrue($0.localizedDescription.contains("audio")) }
  }

  func testUnnamedOpenRequiresOneSignature() throws {
    let cache = GraphCache()
    let url = URL(fileURLWithPath: "multi.tflite")
    XCTAssertThrowsError(try cache.open(url, compute: .cpu(threads: 1))) {
      for key in ["serve", "half", "quant"] { XCTAssertTrue($0.localizedDescription.contains(key)) }
    }
    XCTAssertEqual(try cache.open(url, key: "serve", compute: .cpu(threads: 1)).info.name, "serve")
  }

  func testRuntimeDiagnostics() throws {
    let cache = GraphCache()
    for (file, terms) in [("bad.tflite", ["load", "invalid FlatBuffer", "501"]),
                          ("buffer.tflite", ["output", "first", "memory allocation", "(2)"])] {
      XCTAssertThrowsError(try cache.open(URL(fileURLWithPath: file), compute: .cpu(threads: 1))) {
        for term in terms + [file] { XCTAssertTrue($0.localizedDescription.contains(term), "\($0)") }
        XCTAssertFalse($0.localizedDescription.contains("LiteRt"))
      }
    }
    let graph = try cache.open(URL(fileURLWithPath: "model.tflite"), compute: .cpu(threads: 1))
    XCTAssertThrowsError(try graph.write(["args_0"], [Float]()[...])) {
      XCTAssertTrue($0.localizedDescription.contains("args_0"))
    }
    XCTAssertThrowsError(try graph.run()) { XCTAssertTrue($0.localizedDescription.contains("args_0")) }
  }

  func testNativeQuantization() async throws {
    let model = try await TFLiteModel(contentsOf: URL(fileURLWithPath: "multi.tflite"), compute: .cpu(threads: 1))
    let signature = try XCTUnwrap(model.signatures.first { $0.name == "quant" })
    let q = try XCTUnwrap(signature.inputs[0].quantization)
    XCTAssertEqual(q.scale, 1 / 256)
    XCTAssertEqual(q.zeroPoint, -128)
    XCTAssertFalse(signature.inputs[0].isPerChannelQuantized)
    XCTAssertNil(signature.outputs[0].quantization)
    XCTAssertTrue(signature.outputs[0].isPerChannelQuantized)
    XCTAssertNil(signature.outputs[1].quantization)
    XCTAssertFalse(signature.outputs[1].isPerChannelQuantized)
  }

  #if !(arch(x86_64) && (os(macOS) || targetEnvironment(macCatalyst)))
  func testNativeHalfAndEmptyInput() async throws {
    let model = try await TFLiteModel(contentsOf: URL(fileURLWithPath: "multi.tflite"), compute: .cpu(threads: 1))
    let input = try Tensor([Float16(0.25)], shape: [])
    let output = try await model.run(["samples": input, "empty": Tensor([Float](), shape: [0])])
    XCTAssertEqual(output["echo"], input)
    XCTAssertEqual(try output["echo"]?.floats, [0.25])
  }
  #endif

  func testNativeFailureRequiresExplicitReload() async throws {
    let url = URL(fileURLWithPath: "model.tflite")
    let model = try await TFLiteModel(contentsOf: url, compute: .cpu(threads: 1))
    let opens = test_model_opens()
    do {
      _ = try await model.run(inputs(-1))
      XCTFail("Expected native failure")
    } catch let error as TFLiteError {
      for term in ["model.tflite", "run the compiled model", "runtime failure", "(3)"] {
        XCTAssertTrue(error.description.contains(term))
      }
    }
    for _ in 0..<2 {
      do {
        _ = try await model.run(inputs(1))
        XCTFail("Reused a failed model")
      } catch let error as TFLiteError {
        XCTAssertTrue(error.description.lowercased().contains("reload"))
      }
    }
    XCTAssertEqual(test_model_opens(), opens)
    let fresh = try await TFLiteModel(contentsOf: url, compute: .cpu(threads: 1))
    let output = try await fresh.run(inputs(1))
    XCTAssertEqual(try output["first"]?.floats, [2])
  }

  func testCancellationDuringOutputReads() async throws {
    let model = try await TFLiteModel(contentsOf: URL(fileURLWithPath: "model.tflite"), compute: .cpu(threads: 1))
    let values = try inputs(1)
    for index in 1...2 {
      test_on_read(Int32(index)) { withUnsafeCurrentTask { $0?.cancel() } }
      defer { test_on_read(0, nil) }
      let task = Task { try await model.run(values) }
      do {
        _ = try await task.value
        XCTFail("Returned cancelled outputs")
      } catch is CancellationError {
        XCTAssertEqual(test_read_count(), Int32(index))
      }
    }
    _ = try await model.run(values)
  }

  func testBridgePrecision() {
    var env: OpaquePointer?
    XCTAssertEqual(lrtg_environment_open(&env).code, 0)
    defer { lrtg_environment_close(env) }
    for precision: Int32 in [0, 1, 2, 3, -1, 4] {
      var model: OpaquePointer?
      let opens = test_model_opens()
      let result = lrtg_model_open(env, "model.tflite", precision, 1, &model)
      defer { lrtg_model_close(model) }
      if (0...3).contains(precision) {
        XCTAssertEqual(result.code, 0)
        XCTAssertNotNil(model)
      } else {
        XCTAssertNotEqual(result.code, 0)
        XCTAssertNil(model)
        XCTAssertEqual(test_model_opens(), opens)
      }
    }
  }

  func testRepeatedPreparationRequiresSameSize() {
    var env, model, signature: OpaquePointer?
    var key: UnsafePointer<CChar>?
    XCTAssertEqual(lrtg_environment_open(&env).code, 0)
    defer { lrtg_environment_close(env) }
    XCTAssertEqual(lrtg_model_open(env, "model.tflite", 0, 1, &model).code, 0)
    defer { lrtg_model_close(model) }
    XCTAssertEqual(lrtg_signature_describe(model, 0, &key, &signature).code, 0)
    defer { lrtg_signature_close(signature) }
    for input in [true, false] {
      XCTAssertEqual(lrtg_prepare_buffer(signature, input, 0, 4).code, 0)
      XCTAssertNotEqual(lrtg_prepare_buffer(signature, input, 0, 8).code, 0)
      XCTAssertEqual(lrtg_prepare_buffer(signature, input, 0, 4).code, 0)
    }
  }
  #endif

  func testCancellationDuringCompilation() async {
    let task = Task {
      try GraphFile(url: URL(fileURLWithPath: "model.tflite")).compile { _ in
        withUnsafeCurrentTask { $0?.cancel() }
      }
    }
    do {
      try await task.value
      XCTFail("Returned a cancelled model")
    } catch { XCTAssertTrue(error is CancellationError) }
  }
}
