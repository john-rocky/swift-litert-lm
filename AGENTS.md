# AGENTS.md — for coding agents putting an open LLM into an Apple app

Read this first if someone asked you to run Gemma, a Hugging Face model, or a fine-tuned
model on an iPhone or a Mac from Swift. This file routes you to the right API and the file
that shows it; the README has the code.

**What this is.** A Swift package over Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)
runtime: one dependency line, a streaming chat on the Metal GPU, in-app model download.
Gemma 4 E2B takes text, images and audio. The package also turns long recordings
into text with its own speech models, and it is a backend for Apple's Foundation Models API (iOS 27).
Community package, not affiliated with Google or Apple. Use the `LiteRTFoundation` product for
chat and `LiteRTAudio` for recordings;
`LiteRTLM` is the vendored runtime wrapper, only for code that needs the engine directly.

## Route

| Task | API | Where |
|---|---|---|
| Streaming chat with Gemma 4 on a device | `LiteRTChat(.gemma4_E2B)` then `chat.stream(_:)` | README "Quickstart (Easy mode)" |
| The same with a photo, or with audio | `LiteRTChat(.gemma4_E2B, modalities: .textImage)` or `.all`, then `respond(_:image:)` / `respond(_:audio:)` | README "Quickstart (Easy mode)" |
| Text-only streaming chat with Qwen3 0.6B, a 343 MB download (0.5.0 or later) | `LiteRTChat(.qwen3_0_6B)` then `chat.stream(_:)` | README "Quickstart (Easy mode)" |
| A recording to text: a meeting, a lecture, a voice memo, an hour or longer, with a time for every word, search and subtitles (0.7.0 or later) | `Transcriber(.parakeetUltra)` then `transcribe(_:)` or `transcript(of:)`, `Transcript.export(as: .srt)`; product `LiteRTAudio` | README "Transcribe a recording" |
| A `.tflite` model with fixed input and output sizes, on the GPU where the model allows it: matte, depth, segmentation, style, your own (0.8.0 or later) | `TFLiteModel(repository:file:)` then `image(from:mean:std:)` for a picture or `run(_:)` for named tensors; `TFLiteModel.checked` compares the GPU with the CPU; product `LiteRTGraph` | [docs/any-tflite-model.md](docs/any-tflite-model.md) |
| An Xcode project for a model on Hugging Face, or for a local file (0.8.0 or later) | From a clone, `swift run litert-app <page, link or file> <new folder>`; `--file` picks one of several, `--no-check` skips the run on the Mac. Then edit `Model.swift` and `ContentView.swift` | [docs/app-from-a-link.md](docs/app-from-a-link.md) |
| Separate questions about one text, each from the same starting point (0.7.0 or later) | `LiteRTChat(.gemma4_E2B, maxTokens:)`, send the text once, then `chat.clone().respond(_:)` for each question | README "Quickstart (Easy mode)" |
| Show download, preparation and loading; list and delete models (0.7.0 or later) | `onStage:` on `LiteRTChat`; `ModelStorage().models()`, `delete(_:)` | [docs/easy-mode.md](docs/easy-mode.md#loading) |
| Tool calling, `@Generable`, or an existing `LanguageModelSession` on an open model | `LiteRTLanguageModel(.gemma4_E2B)` then `LanguageModelSession(model:)`; Apple's API is unchanged | README "FM mode" |
| An open model through [AnyLanguageModel](https://github.com/huggingface/AnyLanguageModel)'s `LanguageModelSession` on iOS 17+ / macOS 14+, with `@Generable` output through LiteRT-LM's constrained decoding | `LiteRTLMLanguageModel(.gemma4_E2B)` from [anylanguagemodel-litert-lm](https://github.com/john-rocky/anylanguagemodel-litert-lm), then `LanguageModelSession(model:)` | anylanguagemodel-litert-lm README "Quickstart" and "Structured output" |
| Any `.litertlm` on Hugging Face, no catalog entry | `LiteRTChat(huggingFaceRepo:fileName:)` | README "Shipping the model" |
| A `.litertlm` already on disk (bundled, sideloaded, fine-tuned) | `LiteRTChat(modelFileURL:)` or `LiteRTLanguageModel(modelFileURL:)` | README "Shipping the model" |
| A fine-tuned Hugging Face model, end to end | Convert with [hf-to-litertlm](https://github.com/john-rocky/hf-to-litertlm), then load it here | [docs/recipe-hf-finetune-to-iphone.md](docs/recipe-hf-finetune-to-iphone.md), measured 2026-09-05; data in [docs/recipe.json](docs/recipe.json) |
| A complete app to copy | Chat with attachments, an FM API screen, a model picker | [Samples/LiteRTDemo](Samples/LiteRTDemo) |
| A complete transcription app to copy | Recordings to text, search, playback, subtitles | [Samples/Transcribe](Samples/Transcribe) |
| Check the package resolves before opening Xcode | `git clone https://github.com/john-rocky/swift-litert-lm && cd swift-litert-lm && swift build` | `docs/easy-mode.md` |
| Try Gemma 4 on a Mac before writing an app | From a clone, `swift run litert-chat "<prompt>"`; `--catalog qwen3-0.6b` for the text-only Qwen3 0.6B, `--model <path>` or `--hf <repo> <file>` for another `.litertlm`, `--image <path>` for a PNG or JPEG | README "Try it on a Mac" |

## Rules that fail on a real device when broken

1. **Use 0.8.0 or later.** `.package(url: "https://github.com/john-rocky/swift-litert-lm", from: "0.8.0")`;
   `LiteRTGraph` and the command `litert-app` need 0.8.0, `LiteRTAudio` needs 0.7.0, `chat.reset()` needs 0.6.0, `.qwen3_0_6B` needs 0.5.0.
   Tag 0.1.1, and `main` before 09f04f1, do not compile for iOS with Xcode 26.1.1 or Xcode 27.0 beta 5.
   Versions 0.6.0 to 0.8.0 run LiteRT-LM v0.21.0 (C API 1.2.0). Versions 0.4.0 and 0.5.0 run v0.20.1 (C API 1.1.0).
   Tag 0.2.0 runs LiteRT-LM v0.15.0; tag 0.3.0 runs v0.19.0; tag 0.3.1 runs v0.19.1 (C API 1.0.0).
2. **Metal GPU only engages in an Xcode-signed app on a physical device.** The iOS Simulator
   falls back to CPU. Do not report simulator speed as device speed.
3. **Do not commit or bundle the model.** `LiteRTChat` downloads the `.litertlm` on first launch
   into `Application Support/LiteRTModels` (resumable, single-flight, excluded from iCloud backup).
   Bundle only models of tens of MB; Gemma 4 E2B is about 2.5 GB.
4. **Audio and video do not go through the FM API.** Xcode 27 beta 5 removed the transcript hook.
   Use Easy mode (`LiteRTChat`) for audio and video; FM mode carries text and image.
5. **One turn per conversation for a bundle that embeds the Hugging Face Qwen3 template**
   ([LiteRT-LM#3443](https://github.com/google-ai-edge/LiteRT-LM/issues/3443)). On a Mac, the second
   message on the recipe's bundle fails on v0.15.0 and on v0.19.0. The litert-community files
   `Qwen3-0.6B.litertlm` and `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm` take a second turn on v0.19.0.
   `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm`, the catalog's `.qwen3_0_6B`, also takes a second turn
   on v0.20.1 and v0.21.0 on an iPhone 18 Pro.
   For a bundle that fails, start a new conversation for each turn: `chat.reset()` from 0.6.0, a new
   `LiteRTChat` before that. The recipe has the measurement.
6. **Do not hand-write `Engine` code or depend on the upstream Swift package** when `LiteRTChat`
   covers the task. The runtime wrapper is vendored here on purpose ([`docs/why-vendor.md`](docs/why-vendor.md)).
7. **Measure speed on your own device.** Pass `enableBenchmark: true` and read `chat.lastBenchmark()`;
   `LiteRTChat.memoryFootprintBytes()` gives the app's memory. A number holds for its device, OS and runtime version only.
8. Easy mode needs iOS 16+ / macOS 13+; FM mode needs Xcode 27, and iOS 27 or macOS 27 on the device. In Swift 6 language mode, use 0.6.0
   or later: `LiteRTChat` is `Sendable` from that version.
9. **After `cancel()`, after leaving a `stream(_:)` loop early, or after cancelling the task that reads it,
   call `try await chat.reset()` before the next message.** The canceled conversation
   is over, and its next turn throws. `reset()` starts a new, empty one on the model that is already
   loaded. Use it too when a turn throws and the next one throws as well. Do not make a second
   `LiteRTChat` for this: each one holds its own engine and loads the model again.
10. **A string-only chat template can lose the prompt on v0.19.0, with no error.** If a bundle
    answers something unrelated, read its embedded template for `message.content is string`
    ([`docs/litert-lm-v0.19.0.md`](docs/litert-lm-v0.19.0.md)).
11. **Three names need a module prefix.** With `import FoundationModels` and `import LiteRTFoundation`,
    write `FoundationModels.Tool`. With `import LiteRTFoundation` and `import LiteRTLM`, write
    `LiteRTFoundation.Modality`; with `import LiteRTFoundation` alone, plain `Modality` works.
    With `import FoundationModels` and `import LiteRTAudio`, write `LiteRTAudio.Transcript`.
12. **Transcription stops when the app goes to the background.** Without Apple's background GPU
    entitlement, iOS allows no GPU work there. Cancel the task,
    keep the segments, and go on with `transcribe(url, from: lastSegment.end)`. `LiteRTAudio` reads files, not the
    microphone: for live text use MediaPipe's
    [AudioTranscriber](https://developers.google.com/edge/mediapipe/solutions/audio/audio_transcriber).

## Not this package

- Android → [hfmodels-android](https://github.com/john-rocky/hfmodels-android).
- Converting a model to `.litertlm` → [hf-to-litertlm](https://github.com/john-rocky/hf-to-litertlm).
- Apple's own Core AI runtime (`.aimodel`) → [coreai-kit](https://github.com/john-rocky/coreai-kit).

Maintainer: john-rocky (GitHub). Issues: https://github.com/john-rocky/swift-litert-lm/issues
