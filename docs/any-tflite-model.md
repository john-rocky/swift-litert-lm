# Run a .tflite model from Swift

Add **LiteRTGraph** to an iOS 16+ or macOS 13+ app. This example takes a local
file URL. It needs one float32 input of shape `[1, 2]` and a float32 first output.

```swift
import Foundation
import LiteRTGraph

enum ScoreError: Error { case unexpectedPorts }

func scores(from url: URL) async throws -> [Float] {
  let model = try await TFLiteModel(contentsOf: url, compute: .cpu(threads: 2))
  guard let signature = model.signatures.first(where: {
    $0.inputs.count == 1 && $0.inputs[0].type == .float32 &&
    $0.inputs[0].shape == [1, 2] && $0.outputs.first?.type == .float32
  }), let output = signature.outputs.first else { throw ScoreError.unexpectedPorts }
  let input = signature.inputs[0]
  let values = try Tensor([Float(0.25), 0.75], shape: input.shape)
  let result = try await model.run([input.name: values], signature: signature.name)
  guard let scores = result[output.name] else { throw ScoreError.unexpectedPorts }
  return try scores.floats
}
```

All inputs and outputs of the selected signature need fixed shapes and supported
types (`float32`, `float16`, `int32`, `int64`, `uint8`, `int8`, `bool`). Without a signature
name, exactly one signature must match all input names, types and shapes.
Each tensor can hold up to 2,000,000,000 packed bytes. Where Swift supports
`Float16` (excluding Intel Macs), `float16s` reads half floats and `floats` widens them.

Quantized tensors store raw integers. For a whole-tensor scale and zero point,
convert the codes to real values with this formula.

```swift
if let q = port.quantization {
  let values = codes.map { (Float($0) - Float(q.zeroPoint)) * q.scale }
}
```

A per-channel port has `isPerChannelQuantized == true` and no single `quantization`.

Some models take weights as inputs. `Tensor(bytes:type:shape:)` keeps the bytes without a
copy, so they can stay in the file until the model reads them.

```swift
let file = try Data(contentsOf: url, options: .alwaysMapped)
let weights = try Tensor(bytes: file, type: .float32, shape: shape)
```

## Turn a picture into a matte

```swift
import CoreGraphics
import LiteRTGraph

func matte(for photo: CGImage) async throws -> CGImage {
  let model = try await TFLiteModel(repository: "litert-community/MODNet-LiteRT", file: "modnet.tflite")
  return try await model.image(from: photo, mean: 0.5, std: 0.5)
}
```

The photo is stretched to the size the model takes. A model that sharpens, denoises or enlarges has to
see the photo at its own size, so pass `tileOverlap`. It then runs on overlapping tiles, and the joined result
is as large as the photo, or larger by the factor of the model.

```swift
let model = try await TFLiteModel(repository: "litert-community/real-esrgan-x4v3-litert", file: "realesr_general_x4v3.tflite")
let large = try await model.image(from: photo, tileOverlap: 16)   // 256 × 170 in, 1024 × 680 out
```

For named tensors, use `let output = try await model.run(photo, mean: 0.5, std: 0.5)`.
Without `tileOverlap`, both calls stretch an upright photo to one float32 RGB input in sRGB over black
and apply `(byte / 255 - mean) / std`. The image call needs one floating-point
gray or RGB output. Like `cgImage()`, it clips to 0...1. Pass `signature:` if several
signatures fit. Input and output can use different layouts. Pass `layout: .nhwc`
or `layout: .nchw` to resolve shapes that fit both.

The repository initializer downloads public Hugging Face files to
`Application Support/LiteRTModels/<owner>/<repository>/<file>`. Only one revision
of a file is stored at a time. Downloading another replaces it, so avoid overlapping
loads of different revisions. A completed file at the same URL can be reused.

**Is the GPU's answer right?** A few models run on a GPU without an error and return a wrong result. Check a new
model once, with one real input, and keep the setting it finds:

```swift
let found = try await TFLiteModel.checked(contentsOf: url, sample: [input.name: values])
print(found.compute, found.agreement)   // for example .gpu(.float16) and 0.9999. The CPU when no GPU setting agrees with it
let model = found.model
```

Half precision cannot hold very large sums. If the first answer of a model in half precision has NaN in it, `run`
throws an error that says so. `.gpu(.float32)` or `TFLiteModel.checked` solves it.

GPU precision is a request (default `.gpu(.float16)`). Check `model.placement` to see
where LiteRT placed the operations (`.cpu`, `.gpu` or `.mixed`). There is no
automatic CPU retry. Calls on one model run one after another. A cancelled call
may have to wait for native work to finish. After a native execution failure,
load a new `TFLiteModel`. The old one never reopens the file.
