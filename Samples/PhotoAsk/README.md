# PhotoAsk

One reusable iPhone app for photo-question demos. Choose a photo, pick a prompt or
type a question, and tap **Ask**. The answer streams on screen, then becomes
selectable text, a list of rows, or a checklist you can tick and copy.

## Run on an iPhone

```sh
brew install xcodegen
cd Samples/PhotoAsk
xcodegen generate
open PhotoAsk.xcodeproj
```

Set your development team in Xcode's Signing & Capabilities pane and run on a
physical device. Metal GPU inference only engages in a signed app on a physical
device. The iOS Simulator falls back to the CPU. With the default configuration,
Gemma 4 E2B needs a device with at least 7 GB of RAM; below that, the app shows
the reason instead of loading it.

## Configure a demo

Edit only `Resources/DemoConfig.json` to change the model, title and prompt chips.
Here is the catalog model configuration for a checklist demo.

```json
{
  "title": "PhotoAsk",
  "model": {
    "catalog": "gemma4_E2B",
    "modalities": "textImage"
  },
  "prompts": [
    {
      "label": "To-do list",
      "text": "Turn this into a to-do list. One task per line.",
      "style": "checklist"
    }
  ],
  "defaultPrompt": 0
}
```

For your own Hugging Face model, use this template and replace the placeholders.

```json
{
  "title": "PhotoAsk",
  "model": {
    "huggingFaceRepo": "<org>/<repo>",
    "fileName": "<file>.litertlm",
    "revision": "main",
    "sha256": "<64 lowercase hexadecimal characters>",
    "modalities": "textImage",
    "maxTokens": 2048
  },
  "prompts": [
    {
      "label": "Describe",
      "text": "What is in this photo?",
      "style": "text"
    }
  ],
  "defaultPrompt": 0
}
```

Configuration fields

| Key | Meaning |
|---|---|
| `title` | Screen title (string). |
| `model.catalog` | Optional `LiteRTModel` raw value. When present, HF coordinates are ignored. |
| `model.huggingFaceRepo`, `model.fileName` | Strings required for a custom model. |
| `model.revision` | Optional HF revision, default `main`. |
| `model.sizeBytes` | Optional expected file size in bytes (integer). |
| `model.sha256` | Optional lowercase SHA-256 hex string. A matching `<file>.sha256-ok` records verification. |
| `model.modalities` | `text`, `textImage` (default), or `all`. A photo requires a vision-enabled model. |
| `model.minimumDeviceRAMBytes` | Optional minimum physical RAM in bytes (integer). |
| `model.visualTokenBudget` | Optional per-image visual token budget (integer). |
| `model.maxTokens` | Optional context budget (integer), default 2048. Catalog models use their own runtime settings. |
| `prompts` | Array of chips with string `label`, string `text` and `style` set to `text`, `lines` or `checklist`. |
| `defaultPrompt` | Optional initial chip index (integer), default 0. |

## Model files

PhotoAsk loads models in this order.

1. A matching `.litertlm` file in the app's Documents directory (copy it using
   Finder file sharing, Files or devicectl).
2. A catalog model, using LiteRTChat's built-in download and memory gate.
3. A custom Hugging Face model, using ModelDownloader and any configured
   size and SHA-256 verification.

Downloads are reused from Application Support/LiteRTModels. Each Ask uses a fresh
conversation, and the model is reloaded after the turn. Model files are kept on
the device and should never be bundled with the app or committed to the repository.

## Self-test on device

Launch with one of the cases `answer`, `no-photo`, `empty-question`,
`missing-model`, `low-memory` or `two-asks`.

```sh
xcrun devicectl device process launch --console --device <UDID> -- com.example.photoask -PhotoAskSelfTest answer
```

The real screen remains visible. Each case reports its result to the console
and writes `Documents/selftest-<case>.json`. A normal launch uses the standard
photo picker and interactive question flow.
