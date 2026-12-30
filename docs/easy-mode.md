# What Easy mode handles

This package puts two faces on Google's official [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime:

- **Easy mode** — `LiteRTChat(.gemma4_E2B)`: auto-download, memory-safe, Metal GPU, multimodal. The fastest path from zero to a Gemma 4 chat on a real device.
- **FM mode** — `LiteRTLanguageModel`: a backend for Apple's **Foundation Models** API. Drive LiteRT through `LanguageModelSession(model:)` with `respond` / `streamResponse`, `@Generable` guided generation, `Tool` calling and image attachments. Audio and video frames go through Easy mode.

Apple opened Foundation Models to custom backends in iOS 27 — any type conforming to its `LanguageModel` protocol can drive a `LanguageModelSession`. Apple's own conformers are `SystemLanguageModel` (on-device) and `PrivateCloudComputeLanguageModel` (Private Cloud Compute). `LiteRTLanguageModel` adds Google's runtime as a third-party **on-device** backend — Gemma 4 today, and any `.litertlm` you bring.

## First run

One dependency:

```swift
.package(url: "https://github.com/john-rocky/swift-litert-lm", from: "0.8.0")   // product: LiteRTFoundation
```

This runs LiteRT-LM v0.21.0 (C API 1.2.0).

Five lines to a streaming Gemma 4 chat:

```swift
import LiteRTFoundation

let chat = try await LiteRTChat(.gemma4_E2B)   // first run downloads ~2.5 GB, later runs reuse it
for try await token in chat.stream("Explain quantum computing in one sentence.") {
    print(token, terminator: "")
}
```

Check that it resolves and builds on your Mac before you open Xcode:

```bash
git clone https://github.com/john-rocky/swift-litert-lm && cd swift-litert-lm && swift build
```

## Quickstart, in full

```swift
import LiteRTFoundation

// Downloads the model on first run, brings up the Metal GPU backend, streams tokens.
let chat = try await LiteRTChat(.gemma4_E2B) { progress in
    print("Downloading model… \(Int(progress.fraction * 100))%")
}

for try await token in chat.stream("Explain quantum computing in one sentence.") {
    print(token, terminator: "")
}
```

Multimodal (text + image):

```swift
let chat = try await LiteRTChat(.gemma4_E2B, modalities: .textImage)
let answer = try await chat.respond("What's in this photo?", image: jpegData)
```

Text + image + audio:

```swift
let chat = try await LiteRTChat(.gemma4_E2B, modalities: .all)
let answer = try await chat.respond("Transcribe and summarize.", audio: .file(wavURL))
```

### FM mode — LiteRT as an Apple Foundation Models backend (iOS 27+)

```swift
import FoundationModels
import LiteRTFoundation

let model   = try await LiteRTLanguageModel(.gemma4_E2B)
let session = LanguageModelSession(model: model)        // Apple's exact API

// Text — respond / streamResponse.
let answer = try await session.respond(to: "Explain on-device AI in one sentence.")

// Guided generation — @Generable structured output.
let colors = try await session.respond(generating: PrimaryColors.self) { "List three primary colors." }

// Tools — the model calls your FM Tool; FM runs it and feeds the result back.
let withTool = LanguageModelSession(model: model, tools: [WeatherTool()])
let weather  = try await withTool.respond(to: "What's the weather in Tokyo?")
```

`PrimaryColors` is your own `@Generable` type, and `WeatherTool` is your own `FoundationModels.Tool`. Write that
name in full: this package also exports a type called `Tool`.

> **Audio / video through the FM API — removed in Xcode 27 beta 5.** Apple's
> transcript has no audio/video segment; earlier 27.0 betas exposed a
> `Transcript.CustomSegment` hook that `LiteRTAudioSegment` / `LiteRTVideoSegment`
> rode on, and beta 5 dropped it from the SDK. Audio and video stay available in
> Easy mode (`LiteRTChat`); the FM path carries text and image attachments.

> **Metal GPU note:** the GPU backend only engages in an Xcode-signed app on a *physical* device. The iOS Simulator falls back to CPU.

> **AnyLanguageModel instead of Foundation Models:** [anylanguagemodel-litert-lm](https://github.com/john-rocky/anylanguagemodel-litert-lm) puts this package's runtime behind [AnyLanguageModel](https://github.com/huggingface/AnyLanguageModel)'s `LanguageModelSession` for apps that target iOS 17+ or macOS 14+, and its `@Generable` output goes through LiteRT-LM's constrained decoding.

## What Easy mode owns for you

- **Model download** — up to eight connections at once. In the background, iOS soon pauses a download, and it goes on when the app returns. After the app was closed, the next call goes on from where the download stopped.
- **Memory safety** — refuses to load a model that would jetsam the app on the current device (override with `allowUnsafeMemory: true`), and caps Gemma 4's per-image visual-token budget to bound the GPU working set.
- **GPU + multimodal bring-up** — `EngineConfig(backend: .gpu, visionBackend:…, audioBackend:…)` wired correctly, with only the towers you ask for.

### Loading

`onStage:` on `LiteRTChat` and `LiteRTLanguageModel` reports `.downloading(fraction)`, then `.preparing` or `.loading`, then `.ready`. `.preparing` means that the GPU has no cache for this model yet, so the setup can take a minute or two. A load on the CPU always reports `.loading`. In FM mode, `.downloading` comes while you create the model. The other stages come when it loads, at `prewarm` or at the first answer.

For byte counts, use `onDownloadProgress:`. A trailing closure without a label is that one.

A file that is not there gives `LiteRTChatError.modelFileNotFound`. When a model does not load, `ModelLoadError` says what happened:

| Case | What to do |
|---|---|
| `.incompleteFile` | Download the file again. |
| `.likelyOutOfMemory` | For a model over 2 GB on an iPhone, add the entitlements `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing` to your app. |
| `.engine` | Read `details.underlying`, the error of the runtime. |

`details` also has the URL of the file, its size, and the expected size if it is known.

### Storage

`ModelStorage` lists what is in `Application Support/LiteRTModels`. `cacheBytes` is the runtime's cache for exactly that file, and `delete` removes both.

- Deleting needs an idle app. Finish the downloads and let go of every chat, transcriber and `LiteRTLanguageModel`. In FM mode, call `await LiteRTLanguageModel.releaseCachedEngines()`. Until then, `delete` throws and removes nothing.
- When the files changed after you listed them, `delete` throws too. List them again.
- `deleteUnusedCaches()` removes the caches of older versions of a listed model, and those of catalog models that are gone. It leaves every other file alone.
- When your app also loads a model from another folder, for example from its bundle, name it: `ModelStorage(protectedModelURLs: [url])`. Its cache then stays. A listed model that you name this way, by the `url` of its entry, leaves the list and cannot be deleted.
- `freeSpace()` gives the free bytes of the disk. Plan for about twice the size of a chat model, because of its cache. The speech models have none.

## Model catalog

| Model | Modalities | Size | Notes |
|---|---|---|---|
| `.gemma4_E2B` | text · image · audio | ~2.5 GB | Default hero. The E2B variant whose vision path works on iOS. |
| `.qwen3_0_6B` | text | 343 MB | From version 0.5.0. |

## Projects using swift-litert-lm

- [VivaDicta](https://github.com/n0an/VivaDicta) — an iOS and watchOS
  speech-to-text app. Version 3.12.0 runs Gemma 4 E2B and E4B on-device through
  `LiteRTChat`, from a fork of this package
  ([source](https://github.com/n0an/VivaDicta/blob/v3.12.0/Modules/LocalLLM/Sources/LocalLLM/LiteRTModelManager.swift)).
- [EyePal](https://github.com/yyyug/EyePal) — an iOS assistive app for people
  with visual impairments. It runs Gemma on-device through this package's
  `Engine` and `Conversation` to caption images and answer questions about them
  ([source](https://github.com/yyyug/EyePal/blob/97dec77adafbfe629c6abfaa60e490336a5a9fc1/EyePal/Services/Gemma/GemmaTextRecognitionService.swift)).

Separately, the Foundation Models adapter, `LiteRTLanguageModel`, was ported
into Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) under
`swift/apple_fm/`
([source](https://github.com/google-ai-edge/LiteRT-LM/blob/d17a52fd5c2b4ce1280959309af175caebaac2c3/swift/apple_fm/LiteRTLanguageModel.swift)).
