# Verified on device

What ran on a physical iPhone with this package, and on which version. Runs use the `LiteRTDemo`
self-tests. This page lists what ran and how it ended, not speed: measure speed on your own device with
`enableBenchmark: true`, or run the sample with `LITERT_BENCH=1`.

## Version 0.7.0 (LiteRT-LM v0.21.0)

iPhone 18 Pro, iOS 27.2 beta 3, 2026-12-29 and 2026-12-30, signed Release builds of the two samples. The apps downloaded
their models during the runs. A small local test started the recordings in place of a tap.

| Model | What ran | Result |
|---|---|---|
| `Transcriber(.parakeetUltra)` | five English lectures and an English audiobook, 57 to 79 minutes each, then audiobooks in German (41 minutes), Spanish and French (7 and 6 minutes), one after the other with the model loaded once | the text of each to its end, with word times |
| `Transcriber(.phonon2_5English)` | two English lectures, 60 and 71 minutes, with the model loaded once | the text of each to its end, with word times |
| `Transcriber(.parakeetUltra)`, not on the phone yet | another app in front for 80 seconds during the download | iOS paused the download; it went on when the app was back, to the end |
| Gemma 4 E2B, `maxTokens: 8192` | a chat read about 3,100 tokens, then four clones of it answered one question each | the same answers as a chat that read the text again for each question |
| | two clones of one chat | what was said in one did not reach the other |
| | `reset()` of the first chat, then a question to a clone made before it | the same answer as before the `reset()` |

## Version 0.6.1 (LiteRT-LM v0.21.0)

iPhone 18 Pro, iOS 27.2 beta 3, 2026-12-29, a signed Debug build of the sample, set to download into an
empty folder. The app fetched both Gemma 4 files during the run. The downloader's changed-file cases ran on a Mac with a
local server.

| Model | What ran | Result |
|---|---|---|
| Gemma 4 E2B (2,481,831,936 bytes) | a download, then two turns in one chat | answered both; the second used the first |
| | text, a photo and audio in one `.all` chat | answered all three |
| | two text turns, then `reset()` before each of text, audio, a photo and text | answered all, with the model loaded once |
| | `cancel()` during an answer, called twice, then `reset()` | answered in the same chat |
| | `reset()` while an answer was streaming: after `cancel()`, and without it, called twice at once | the answer stopped; the next turn answered in the same chat |
| | an input longer than the context | threw; the next turn answered, before and after `reset()` |
| | a missing file, random bytes, a cut-off file, a directory, the RAM check | each threw with a message; a new chat answered |
| | Foundation Models API: one and four image attachments, a follow-up about an image, `@Generable`, a tool call | answered |
| Gemma 4 E4B (3,486,040,064 bytes), `modalities: .all` | a download, two text turns, then `reset()` before each of text and audio | answered all, with the model loaded once |
| | `reset()`, then a photo | threw; after `reset()` the next text turn answered |
| Qwen3 0.6B (`.qwen3_0_6B`), already on the phone | two turns in one chat | answered both; the second used the first |
| | an image, then audio, which it does not take | each threw; the chat answered afterwards |

## Version 0.6.0 (LiteRT-LM v0.21.0)

iPhone 18 Pro, iOS 27.2 beta 3, 2026-12-28, a signed Debug build of the sample. Gemma 4 E2B was an
earlier file, not the one 0.6.1 downloads.

| Model | What ran | Result |
|---|---|---|
| Gemma 4 E2B | two turns in one chat | answered both; the second used the first |
| | text, a photo and audio in one `.all` chat | answered all three |
| | `cancel()` during an answer, called twice, then `reset()` | answered in the same chat |
| | `reset()` while an answer was streaming: after `cancel()`, and without it, called twice at once | the answer stopped; the next turn answered in the same chat |
| | an input longer than the context | threw; the next turn answered, before and after `reset()` |
| | a missing file, random bytes, a cut-off file, a directory, the RAM check | each threw with a message; a new chat answered |
| | Foundation Models API: one and four image attachments, a follow-up about an image, `@Generable`, a tool call | answered |
| Qwen3 0.6B (`.qwen3_0_6B`) | two turns in one chat | answered both; the second used the first |
| | an image, then audio, which it does not take | each threw; the chat answered afterwards |

Three device findings on v0.13.1, baked into the catalog so the API "just works":

- **Audio encoder must run on CPU.** The `.litertlm` marks the audio sections
  `section_backend_constraint: cpu`; passing a GPU audio backend makes the engine
  refuse to initialize.
- **Vision encoder must run on CPU on iOS.** The Metal GPU delegate fails to
  prepare the encoder's `STABLEHLO_COMPOSITE` op (createConversation → INTERNAL
  error); CPU/XNNPACK compiles it fine.
- **Bring towers up one at a time.** Initializing text + vision + audio + the
  speculative drafter *simultaneously* overruns the GPU weight-conversion budget
  (`std::bad_alloc`). Each tower in isolation is small, so Easy mode
  brings up only what you ask for.

**FM mode, also verified on device** (`LITERT_FM=1`, iPhone 17 Pro, LiteRT-LM v0.13.1): `respond` /
`streamResponse`, guided generation (`respond(generating:)` → a structured
`@Generable` result), tool calling (the model calls your `Tool`, FM runs it, the
result feeds back into the answer). Audio and video frames went through the same API at the time;
Xcode 27 beta 5 removed the hook they used, and they now go through `LiteRTChat`. A note on audio: Gemma 4's audio tower is built for
transcription, translation, and audio understanding (per Google's docs) — not as
a conversational voice assistant — so audio is treated as an understanding task.

## Runs on LiteRT-LM v0.20.1

Two files from litert-community ran on an iPhone 18 Pro (iOS 27.2 beta 3) with LiteRT-LM v0.20.1 on
2026-12-11. A signed Debug build of the sample, with an added test file, loaded each
from disk with `LiteRTChat(modelFileURL:)`. The app did not crash in any of these runs.

| File | Check | Result |
|---|---|---|
| `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm` (343,490,560 bytes), text only | two turns in one chat | answered both |
| | one turn in a new chat | answered |
| | cancel during a stream, then one turn in a new chat | answered |
| `gemma-4-E4B-it.litertlm` (3,659,530,240 bytes), `modalities: .all` | two text turns in the first chat of the process | answered both |
| | one audio turn in the first chat of the process | answered "Have a wonderful day." |
| | one image turn in the first chat of the process, two runs | threw both times |
| | a second chat in the same process, after the first was released | could not be created |

The image turn threw `Invalid response from native layer: INTERNAL`, from
`vision_litert_compiled_model_executor.cc:799`, after the log line
`XNNPack delegate failed to reshape runtime`. The second chat threw
`Failed to create engine: litert_lm_engine_create failed with status 2: UNKNOWN`, and the log gave
`Failed to map, error: Cannot allocate memory`. Neither cause is known. Gemma 4 E4B was not run
without the image and audio encoders.

The catalog entry `.qwen3_0_6B` ran on the same iPhone on 2026-12-12, in a signed Debug build of the
commit that added it. `LiteRTChat(.qwen3_0_6B)` downloaded the file from Hugging Face, answered two
turns in one chat, and threw `LiteRTChatError` for an image and for an audio input.
`LiteRTLanguageModel(.qwen3_0_6B)` answered `respond` and `streamResponse` through the Foundation
Models API. In the same build, the Gemma 4 E2B self-tests passed: the two-turn chat, the failure
paths, the long input in the chat screen, the `.all` chat and the Foundation Models API check.
