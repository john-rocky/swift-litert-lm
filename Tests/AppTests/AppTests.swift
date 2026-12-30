import Foundation
import LiteRTFoundation
import XCTest
@testable import litert_app

final class AppTests: XCTestCase {
  func testLinks() throws {
    let link = try Link("https://huggingface.co/org/page/blob/v1/sub/file%20name.tflite?download=true")
    XCTAssertEqual(link.id, "org/page")
    XCTAssertEqual(link.revision, "v1")
    XCTAssertEqual(link.file, "sub/file name.tflite")
    XCTAssertEqual(try Link("https://hf.co/org/page/").id, link.id)
    for wrong in ["https://example.com/org/page", "page", "org/..", "org/page/blob/main"] {
      XCTAssertThrowsError(try Link(wrong), wrong)
    }
  }

  func testChoice() throws {
    let files = ["small.tflite": 9, "x_gpu_fp16.tflite": 20, "model.mt6993.tflite": 5]
    XCTAssertEqual(try page("org/page", files).asset.name, "x_gpu_fp16.tflite")
    XCTAssertEqual(try page("org/page", files, pick: "small.tflite").asset.name, "small.tflite")
    XCTAssertThrowsError(try page("org/page", files, pick: "model.mt6993.tflite"))
    XCTAssertThrowsError(try page("org/page", ["model.bin": 5]))
    XCTAssertThrowsError(try page("org/page", files, gated: true)) {
      XCTAssertTrue($0.localizedDescription.contains("https://huggingface.co/org/page"))
    }
    for name in ["model.Google_Tensor_G5.tflite", "model.SM8850.tflite", "model-web.litertlm", "x_qualcomm.tflite"] {
      XCTAssertFalse(Asset(name, size: 1).portable, name)
    }
  }

  // The package checks one file of these pages on iPhones, so the command takes that file and its commit.
  func testCheckedFile() throws {
    for model in LiteRTModel.allCases {
      let files = [model.fileName: 100, "smaller.litertlm": 1]
      let source = try page(model.huggingFaceRepo, files)
      XCTAssertEqual(source.asset.name, model.fileName)
      XCTAssertEqual(source.revision, model.revision)
      let other = try page(model.huggingFaceRepo, files, pick: "smaller.litertlm")
      XCTAssertEqual(other.asset.name, "smaller.litertlm")
      XCTAssertEqual(other.revision, "abc")
    }
  }

  func testPictures() throws {
    let photo = GraphPort(name: "args_0", shape: [1, 3, 64, 64], type: "float32")
    func sample(_ id: String, _ output: [Int], _ card: String) throws -> (Recipe, Sample) {
      let signature = Signature(name: "serving_default", inputs: [photo],
                                outputs: [GraphPort(name: "output_0", shape: output, type: "float32")])
      let source = try page(id, ["model.tflite": 9]).withCard(card)
      let plan = try XCTUnwrap(Recipe(signature, source: source, packed: []))
      return (plan, GraphSample(source: source, signature: signature, bundled: false).picture(plan))
    }
    let (matte, cut) = try sample("org/matte", [1, 1, 64, 64], "Input: RGB in [-1, 1]. Output: alpha matte.")
    XCTAssertEqual(matte.kind, .matte)
    XCTAssertEqual(matte.scale, .signed)
    XCTAssertTrue(cut.code.contains("mean: 0.5, std: 0.5, layout: .nchw"))
    let (lines, drawing) = try sample("org/sketch", [1, 1, 64, 64],
                                      "Input in [0, 1]. Output in [0, 1]. Min-max normalize, then **invert** for dark strokes.")
    XCTAssertEqual(lines.kind, .picture)
    XCTAssertTrue(lines.inverted)
    XCTAssertTrue(drawing.code.contains("1 - ($0 - low) / span"))
    XCTAssertFalse(try sample("org/sketch", [1, 1, 64, 64], "Output in [0, 1].").0.inverted)
    let (parts, legend) = try sample("org/segmentation", [1, 3, 32, 32],
                                     "mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]\nclasses: `road, tree, sky`")
    XCTAssertEqual(parts.kind, .parts)
    XCTAssertEqual(parts.scale, .imageNet)
    XCTAssertTrue(legend.view.contains("tree"))
    let (classes, words) = try sample("org/scenes", [1, 10], "")
    XCTAssertEqual(classes.kind, .classes)
    XCTAssertTrue(words.code.contains("// Guessed: ImageNet input"))
    let (objects, names) = try sample("org/objects", [1, 1000], "Trained on ImageNet")
    XCTAssertEqual(objects.kind, .classes)
    XCTAssertTrue(names.view.contains("imagenet-1k-id2label.json"))
    XCTAssertTrue(names.code.contains("ImageNet class names"))
    let (picture, sharper) = try sample("org/sharpen", [1, 3, 256, 256], "Pixels in [0, 1]")
    XCTAssertEqual(picture.kind, .picture)
    XCTAssertEqual(picture.scale, .unit)
    XCTAssertEqual(picture.enlarges, 4)
    XCTAssertTrue(sharper.code.contains("graph.image(from: photo, signature: \"serving_default\", tileOverlap: 16)"))
    XCTAssertNil(try sample("org/style", [1, 3, 64, 64], "").0.enlarges)
  }

  func testDetectors() throws {
    let photo = GraphPort(name: "images", shape: [1, 64, 64, 3], type: "float32")
    func sample(_ id: String, _ outputs: [(String, [Int])], packed: [String] = []) throws -> Sample? {
      let ports = outputs.map { GraphPort(name: $0.0, shape: $0.1, type: "float32") }
      let signature = Signature(name: "detect", inputs: [photo], outputs: ports), source = try page(id, ["model.tflite": 9])
      guard let plan = Recipe(detector: signature, source: source, packed: packed) else { return nil }
      return GraphSample(source: source, signature: signature, bundled: false).picture(plan)
    }
    // 8 x 8, 4 x 4 and 2 x 2 cells.
    let cells = try XCTUnwrap(sample("org/yolox-small", [("rows", [1, 84, 85])]))
    XCTAssertTrue(cells.code.contains("let bgr") && cells.code.contains("start += 85"))
    XCTAssertTrue(cells.view.contains("toothbrush"))
    XCTAssertNil(try sample("org/yolox-small", [("rows", [1, 85, 85])]))
    XCTAssertNil(try sample("org/other", [("rows", [1, 84, 85])]))
    let list = [("place", [1, 25, 4]), ("kind", [1, 25]), ("score", [1, 25]), ("count", [1])]
    let boxes = try XCTUnwrap(sample("org/finder", list, packed: ["leaf", "fruit"]))
    XCTAssertTrue(boxes.code.contains(#"result["place"]"#) && boxes.code.contains(#"result["kind"]"#))
    XCTAssertTrue(boxes.view.contains("fruit"))
    XCTAssertNil(try sample("org/finder", [("place", [1, 25, 4]), ("a", [1, 25]), ("b", [1, 25]), ("count", [1])]))
  }

  func testHelperFile() throws {
    XCTAssertEqual(try page("org/BigPicture-LiteRT", ["finder_gpu_fp16.tflite": 1, "bigpicture.tflite": 9]).asset.name, "bigpicture.tflite")
    XCTAssertEqual(try page("org/BigPicture-LiteRT", ["b.tflite": 2, "a.tflite": 9]).asset.name, "b.tflite")
  }

  func testJoints() throws {
    let photo = GraphPort(name: "x", shape: [1, 3, 64, 48], type: "float32")
    func sample(_ id: String, _ outputs: [[Int]]) throws -> Sample? {
      let ports = outputs.enumerated().map { GraphPort(name: "out\($0)", shape: $1, type: "float32") }
      let signature = Signature(name: "pose", inputs: [photo], outputs: ports), source = try page(id, ["model.tflite": 9])
      guard let plan = Recipe(detector: signature, source: source, packed: []) else { return nil }
      return GraphSample(source: source, signature: signature, bundled: false).picture(plan)
    }
    // The output along the width can come second.
    let body = try XCTUnwrap(sample("org/pose", [[1, 17, 128], [1, 17, 96]]))
    XCTAssertTrue(body.code.contains(#"let across = try result["out1"]"#) && body.code.contains("(15, 13)"))
    let animal = try XCTUnwrap(sample("org/animal-pose", [[1, 17, 96], [1, 17, 128]]))
    XCTAssertTrue(animal.code.contains("(3, 4)") && animal.view.contains("one animal"))
    let other = try XCTUnwrap(sample("org/pose", [[1, 30, 96], [1, 30, 128]]))
    XCTAssertTrue(other.code.contains("bones: [(Int, Int)] = []") && !other.view.contains("Model.bones"))
    XCTAssertNil(try sample("org/pose", [[1, 17, 90], [1, 17, 128]]))
    for count in [17, 21, 133] {
      XCTAssertTrue(Detections.skeleton(count: count, hint: "").bones.allSatisfy { $0.0 < count && $0.1 < count })
    }
  }

  func testErasers() throws {
    func sample(_ id: String, _ inputs: [(String, [Int])]) throws -> Sample? {
      let ports = inputs.map { GraphPort(name: $0.0, shape: $0.1, type: "float32") }
      let signature = Signature(name: "fill", inputs: ports, outputs: [GraphPort(name: "out", shape: [1, 3, 64, 64], type: "float32")])
      let source = try page(id, ["model.tflite": 9])
      return Eraser(signature, source: source).map(GraphSample(source: source, signature: signature, bundled: false).eraser)
    }
    let joined = try XCTUnwrap(sample("org/migan-small", [("x", [1, 4, 64, 64])]))
    XCTAssertTrue(joined.code.contains("keep.map { $0 - 0.5 } + known, shape: [1, 4, 64, 64]"))
    XCTAssertTrue(joined.view.contains("Undo"))
    let separate = try XCTUnwrap(sample("org/lama-small", [("hole", [1, 64, 64, 1]), ("photo", [1, 64, 64, 3])]))
    XCTAssertTrue(separate.code.contains(#""photo": image, "hole": mask"#))
    XCTAssertNil(try sample("org/other", [("x", [1, 4, 64, 64])]))
    XCTAssertNil(try sample("org/lama-small", [("x", [1, 5, 64, 64])]))
  }

  func testWrapper() throws {
    let state = GraphPort(name: "class", shape: [3], type: "int32")
    let audio = GraphPort(name: "input", shape: [1, 16], type: "float32")
    let signature = Signature(name: "decode-1", inputs: [state, audio], outputs: [state, audio])
    let source = try page("org/page", ["model.tflite": 9])
    XCTAssertNil(Recipe(signature, source: source, packed: []))
    let code = try GraphSample(source: source, signature: signature, bundled: false).wrapper().code
    XCTAssertTrue(code.contains("func callAsFunction(class2: Tensor, input: Tensor)"))
    XCTAssertTrue(code.contains("(class2: Tensor, input: Tensor)"))
  }

  func testProject() throws {
    let source = try page("org/words", ["words.litertlm": 9])
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("Talk " + UUID().uuidString.prefix(8))
    defer { try? FileManager.default.removeItem(at: folder) }
    let project = try Project(folder.path)
    try project.write(source: source, sample: source.chatSample(bundled: false), model: nil)
    XCTAssertThrowsError(try Project(folder.path), "The folder is in use now")
    let file = folder.appendingPathComponent("\(project.name).xcodeproj/project.pbxproj")
    let root = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: file), format: nil) as? [String: Any])
    let objects = try XCTUnwrap(root["objects"] as? [String: [String: Any]])
    XCTAssertEqual(objects[try XCTUnwrap(root["rootObject"] as? String)]?["isa"] as? String, "PBXProject")
    let paths = objects.values.filter { $0["isa"] as? String == "PBXFileReference" && $0["sourceTree"] as? String == "<group>" }
    XCTAssertEqual(paths.count, 4)
    for item in paths {
      let path = try XCTUnwrap(item["path"] as? String)
      XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appendingPathComponent(path).path), path)
    }
  }

  private func page(_ id: String, _ files: [String: Int], pick: String? = nil, gated: Bool = false) throws -> Source {
    let list = files.map { ["rfilename": $0.key, "size": $0.value] as [String: Any] }
    let data = try JSONSerialization.data(withJSONObject: ["sha": "abc", "gated": gated, "siblings": list] as [String: Any])
    return try Link(id).select(data, pick: pick, announce: { _ in })
  }
}
