# swift-litert-lm

Run Gemma 4 and other open models inside your iPhone or Mac app. Add one Swift package, and your app downloads the model, then chats on the Metal GPU, with no server. Gemma 4 E2B also takes images and audio. On iOS 27 the same model also works behind Apple's own `LanguageModelSession`. The package also [turns long recordings into text](#transcribe-a-recording) and [runs `.tflite` models](#run-a-tflite-model), and it can [write the iPhone app for you](#from-a-model-link-to-an-iphone-app) from the link of a model.

To try it before you write any app code, run its command line chat on a Mac, without an Xcode project:

```sh
git clone https://github.com/john-rocky/swift-litert-lm && cd swift-litert-lm
swift run litert-chat "Explain on-device AI in one sentence."
```

The first run downloads Gemma 4 E2B (about 2.5 GB) from Hugging Face, so it needs the network and at least that much free disk. The command line chat runs on macOS only. In an iPhone app, Gemma 4 E2B needs a physical device with at least 7 GB of RAM, and about 5 GB of free disk: the runtime also writes a cache about as large as the model.

<p align="center">
  <img src="https://github.com/user-attachments/assets/91567f7d-6916-4cca-a399-3c385c82ab51" alt="LiteRTDemo on iPhone 17 Pro" width="280">
</p>
<p align="center"><i>Gemma 4 E2B on an iPhone, with text, photos, microphone audio and video frames in one chat.</i></p>

This is a community package over Google's [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime. It downloads the model, checks that the device has the memory for it and sets up the GPU. Fetching LiteRT-LM as a SwiftPM dependency needs `git-lfs`, and this package does not. It is not affiliated with Google or Apple.

## Quickstart (Easy mode)

The simplest way in is `LiteRTChat`. In Xcode, paste the repo URL into **File → Add Package Dependencies…** and add the `LiteRTFoundation` product. In a `Package.swift`:

```swift
.package(url: "https://github.com/john-rocky/swift-litert-lm", from: "0.8.0")
// and in your target's dependencies:
.product(name: "LiteRTFoundation", package: "swift-litert-lm")
```

Then stream a Gemma 4 chat. The first run downloads about 2.5 GB from Hugging Face, and later runs reuse it:

```swift
import LiteRTFoundation

let chat = try await LiteRTChat(.gemma4_E2B) { progress in
    print("Downloading model… \(Int(progress.fraction * 100))%")
}

for try await token in chat.stream("Explain quantum computing in one sentence.") {
    print(token, terminator: "")
}
```

Run it on a physical device with at least 7 GB of RAM. Below that, `LiteRTChat` refuses to load the model instead of letting iOS kill the app, and the iOS Simulator falls back to the CPU.

For a photo, or for audio:

```swift
let chat = try await LiteRTChat(.gemma4_E2B, modalities: .textImage)
let answer = try await chat.respond("What's in this photo?", image: jpegData)
```

```swift
let chat = try await LiteRTChat(.gemma4_E2B, modalities: .all)
let answer = try await chat.respond("Transcribe and summarize.", audio: .file(wavURL))
```

Video goes in as frames. `VideoFrameSampler` samples them, and `respond` takes them as `images:`.

A stop button and a new-chat button keep the model in memory, so the next answer starts without loading it again:

```swift
try chat.cancel()         // stops the answer; its stream ends with an error
try await chat.reset()    // a new, empty conversation on the same model; also needed after a stop, or after leaving the loop early
```

To ask separate questions about one text, send the text once, then ask each question in a clone. A clone starts from everything said so far, uses the same loaded model, and does not see the other clones' questions:

```swift
let chat = try await LiteRTChat(.gemma4_E2B, maxTokens: 8192)   // room for the whole chat; the default is 2,048 tokens
_ = try await chat.respond("Read this text. Reply with OK.\n\n" + longText)

let answer = try await chat.clone().respond("What was decided about the budget?")
```

From version 0.5.0, `LiteRTChat(.qwen3_0_6B)` runs Qwen3 0.6B, a text-only model with a 343 MB download.

After the download, the first start also prepares the model for the GPU, which can take a minute or two. `onStage` tells your app what it is waiting for:

```swift
let chat = try await LiteRTChat(.gemma4_E2B, onStage: { stage in
    switch stage {
    case .downloading(let fraction): print("Downloading \(Int(fraction * 100))%")
    case .preparing: print("Preparing the model for this device")
    case .loading: print("Loading")
    case .ready: print("Ready")
    }
})
```

`ModelStorage` lists the models with their caches and removes them:

```swift
let storage = ModelStorage()
let entries = try storage.models()
for entry in entries { print(entry.name, entry.modelBytes, entry.cacheBytes) }

// Both calls below throw while any chat, transcriber or download is still in use.
try storage.deleteUnusedCaches()    // what older versions of a model left behind
if let entry = entries.first { try storage.delete(entry) }    // one model and its cache
```

[Loading and storage](docs/easy-mode.md#loading) has the details, and what to do when a model does not load.

## Transcribe a recording

`LiteRTAudio` turns a recording of an hour or more into text, with a time for every word. After the first download it needs no network.

```swift
.product(name: "LiteRTAudio", package: "swift-litert-lm")
```

```swift
import LiteRTAudio

let transcriber = try await Transcriber(.parakeetUltra) { print("Downloading… \(Int($0.fraction * 100))%") }

for try await segment in transcriber.transcribe(recordingURL) {
    print(segment.start, segment.text)      // about 30 seconds of speech at a time
}
```

Ask for the whole transcript to search it, or to write subtitles or notes:

```swift
import Foundation

let transcript = try await transcriber.transcript(of: recordingURL)
for word in transcript.words(matching: "budget") { print(word.start, word.text) }

try transcript.export(as: .srt).write(to: subtitleURL, atomically: true, encoding: .utf8)   // or .vtt, .markdown, .text
```

- `.parakeetUltra` (1.3 GB) covers 25 European languages. `.phonon2_5English` (1.5 GB) is for English.
- It reads audio and video files that AVFoundation can decode, piece by piece, so a long recording is never in memory whole.
- iOS stops the work when your app goes to the background. Cancel the task there, and go on later with `transcribe(recordingURL, from: lastSegment.end)`.
- For live text from the microphone, use MediaPipe's [AudioTranscriber](https://developers.google.com/edge/mediapipe/solutions/audio/audio_transcriber).

The app in [Samples/Transcribe](Samples/Transcribe) lists recordings and writes the text as it arrives. Share a recording to it from Voice Memos or Files. Tap a paragraph, or a word you searched for, to play the recording from there.

## From a model link to an iPhone app

```sh
git clone https://github.com/john-rocky/swift-litert-lm && cd swift-litert-lm
swift run litert-app litert-community/MODNet-LiteRT ~/Desktop/Matte
```

This writes an Xcode project for that one model. Open `~/Desktop/Matte/Matte.xcodeproj`, choose your team and a bundle identifier of your own in Signing & Capabilities, and press Run: the app takes a photo and cuts the person out of it. The code is short and yours to change, about 45 lines in `Model.swift` and one screen in `ContentView.swift`.

| The model | The app |
|---|---|
| gives back a picture, a cut-out, a depth map or a mask | a photo, the result with a slider to compare, and a share button |
| names what is in a picture | a photo and the three best answers |
| finds things in a picture (YOLOX, or a model that gives finished boxes) | a photo with a box and a name around each thing |
| finds the joints of a body, a hand or an animal, or the points of a face (RTMPose) | a photo with the points and, except on a face, the lines between them |
| fills a hole in a picture (MI-GAN, or LaMa, which can leave a pale patch) | rub over a small thing in a photo and it is gone, with undo |
| chats (`.litertlm`) | a chat with a streaming answer, and photos in it for Gemma 4 E2B |
| anything else with fixed input and output sizes, also most other detectors | a typed Swift function around the model, and a screen that calls it once with zeros and shows the shapes and the time |

The command reads the inputs and outputs from the model file and the pixel range from the model file or the page. A comment in `Model.swift` says what it read and what it had to guess. On a Mac it also runs the model once and keeps the GPU only if its answer agrees with the CPU's. [Links to try, and more about it](docs/app-from-a-link.md).

## Run a .tflite model

`LiteRTGraph` runs `.tflite` models with fixed input and output sizes, on the GPU where the model allows it: a matte, a depth map, a painting style, or a model you trained.

```swift
.product(name: "LiteRTGraph", package: "swift-litert-lm")
```

```swift
import LiteRTGraph

let model = try await TFLiteModel(repository: "litert-community/MODNet-LiteRT", file: "modnet.tflite")
let matte = try await model.image(from: photo, mean: 0.5, std: 0.5)      // CGImage in, CGImage out
```

- `run(_:)` takes and returns named tensors, for models that do not map a picture to a picture.
- `tileOverlap: 16` runs a model that sharpens, denoises or enlarges on overlapping tiles, so the photo keeps its own size.
- `model.placement` says whether the GPU took the whole model, a part of it or nothing.
- Some models run on a GPU without an error and give a wrong result. `TFLiteModel.checked` compares the GPU with the CPU on one of your inputs and picks a setting that agrees.

[Run a .tflite model from Swift](docs/any-tflite-model.md) shows each of these.

## FM mode: a backend for Apple's Foundation Models API

Apple opened Foundation Models to custom backends in iOS 27. `LiteRTLanguageModel` drives LiteRT-LM through `LanguageModelSession(model:)`, with `@Generable` output, tool calling and image attachments:

```swift
import FoundationModels
import LiteRTFoundation

let model   = try await LiteRTLanguageModel(.gemma4_E2B)
let session = LanguageModelSession(model: model)

// Plain text.
let answer = try await session.respond(to: "Explain on-device AI in one sentence.")

// Structured output. PrimaryColors is your own @Generable type.
let colors = try await session.respond(generating: PrimaryColors.self) {
    "List three primary colors."
}

// Tools. WeatherTool is your own FoundationModels.Tool, and the framework runs it for the model.
let withTool = LanguageModelSession(model: model, tools: [WeatherTool()])
let weather  = try await withTool.respond(to: "What's the weather in Tokyo?")
```

Audio and video only work in Easy mode, because the Foundation Models API has no way to pass them.

Before iOS 27, [anylanguagemodel-litert-lm](https://github.com/john-rocky/anylanguagemodel-litert-lm) gives you the same `LanguageModelSession` API on iOS 17+ or macOS 14+, through [AnyLanguageModel](https://github.com/huggingface/AnyLanguageModel).

Google [merged this adapter](https://github.com/google-ai-edge/LiteRT-LM/commit/c765ade83170d9ea10d19a73f8f5998e94a85cfd) into [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM/blob/d17a52fd5c2b4ce1280959309af175caebaac2c3/swift/apple_fm/LiteRTLanguageModel.swift) in July 2026.

## Try it on a Mac

From a clone, `swift run litert-chat "<prompt>"` streams Gemma 4 E2B's answer. If the first download is interrupted, the next run resumes it. `swift run litert-chat --help` prints:

```text
Usage: swift run litert-chat [options] [prompt]

With no prompt, read one prompt per line from stdin until EOF.
With no model option, download and use Gemma 4 E2B.

  --model <path>       Use a local .litertlm file.
  --hf <repo> <file>   Download a .litertlm file from Hugging Face.
  --catalog <name>     Use gemma4-e2b or qwen3-0.6b (text only).
  --image <path>       Attach a PNG or JPEG to the first prompt.
  --max-tokens <n>     Limit generated tokens per answer.
  --help               Show this help.
  --                   Treat the following argument as the prompt.
```

Prompts from stdin share one conversation, so a later prompt can refer to an earlier one.

On an error, it prints the reason to standard error and exits with status 1. A `--model` path that does not exist prints `The model file does not exist.`, and when the model download cannot reach Hugging Face it prints `Could not download the model from Hugging Face.`

## Sample app

`Samples/LiteRTDemo` is a SwiftUI chat with photo, microphone and video attachments. Its **FM API** screen runs the same model through Foundation Models, including a live tool call:

<p align="center">
  <img src="https://github.com/user-attachments/assets/0a25f1a0-f173-473a-9cbf-2ce3e987a308" alt="Tool calling through the Foundation Models API, on-device" width="280">
</p>

```bash
cd Samples/LiteRTDemo
open LiteRTDemo.xcodeproj       # set your DEVELOPMENT_TEAM, run on a device
```

## Shipping the model

Gemma 4 E2B is about 2.5 GB, so don't commit it or bundle it in your app. By default, the package downloads the `.litertlm` on first launch into `Application Support/LiteRTModels`, excluded from iCloud backup, and reuses it afterward.

Any `.litertlm` on Hugging Face loads the same way:

```swift
let chat = try await LiteRTChat(
    huggingFaceRepo: "litert-community/gemma-4-E4B-it-litert-lm",
    fileName: "gemma-4-E4B-it.litertlm")   // text-only by default; pass modalities: .all if it has them
```

On an iPhone 18 Pro with `modalities: .all`, Gemma 4 E4B answered text and audio, but a photo failed ([what ran](docs/verified-on-device.md#version-061-litert-lm-v0210)). The model and its cache took about 11 GB. For photos on an iPhone, use Gemma 4 E2B. For a new chat, call `reset()`.

To load a file that is already on the device:

```swift
// Easy mode.
let chat = try await LiteRTChat(modelFileURL: url, modalities: .all)

// FM mode.
let model = try LiteRTLanguageModel(modelFileURL: url)
let session = LanguageModelSession(model: model)
```

## Requirements

- iOS 16+ / macOS 13+ for Easy mode, `LiteRTAudio` and `LiteRTGraph`. FM mode requires Xcode 27, and iOS 27 or macOS 27 on the device. `Samples/Transcribe` requires iOS 17.
- Swift 5 or Swift 6 language mode. For Swift 6, use version 0.6.0 or later.
- An iPhone or a Mac for Metal GPU inference, not the Simulator. Gemma 4's image and audio encoders run on the CPU.
- The sample apps have no memory entitlements. For models over 2 GB on iPhone, check the memory entitlements if the load error suggests them.
- Versions 0.6.0 to 0.8.0 run LiteRT-LM v0.21.0. Versions 0.4.0 and 0.5.0 run LiteRT-LM v0.20.1. Version 0.3.1 runs LiteRT-LM v0.19.1. Version 0.3.0 runs LiteRT-LM v0.19.0.

## Documentation

- [Fine-tuned model to iPhone](docs/recipe-hf-finetune-to-iphone.md): convert with hf-to-litertlm, add it to an app, verify
- [Other ways to ship the model](docs/shipping-the-model.md): your own host, bundling, On-Demand Resources
- [LiteRT-LM v0.19.0](docs/litert-lm-v0.19.0.md): what changed for an app in that version
- [Verified on device](docs/verified-on-device.md): what ran on an iPhone, and on which version
- [Sample app details](docs/sample-app.md): self-tests and the demo-video mode
- [Run a .tflite model from Swift](docs/any-tflite-model.md): pictures, named tensors, GPU or CPU
- [What Easy mode handles](docs/easy-mode.md): the downloader, memory checks and the model catalog
- [Why the wrapper is vendored](docs/why-vendor.md)
- [Roadmap](docs/roadmap.md)

## Projects using swift-litert-lm

- [VivaDicta](https://github.com/n0an/VivaDicta): speech-to-text for iOS and watchOS, with Gemma 4 on-device from [a fork of this package](https://github.com/n0an/VivaDicta/blob/v3.12.0/Modules/LocalLLM/Sources/LocalLLM/LiteRTModelManager.swift)
- [EyePal](https://github.com/yyyug/EyePal): an assistive iOS app that [captions images and answers questions about them](https://github.com/yyyug/EyePal/blob/97dec77adafbfe629c6abfaa60e490336a5a9fc1/EyePal/Services/Gemma/GemmaTextRecognitionService.swift) for people with visual impairments

## License

Apache-2.0. Includes software developed by Google LLC (the vendored LiteRT-LM Swift wrapper and the prebuilt runtime binaries). See `LICENSE` and `NOTICE`. Each model keeps its own license.
