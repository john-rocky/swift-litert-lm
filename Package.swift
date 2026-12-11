// swift-tools-version: 5.9
//
// swift-litert-lm — LiteRT-LM on iPhone, the easy way, and as an Apple
// Foundation Models backend.
//
// This package layers two faces on top of Google's official LiteRT-LM runtime:
//   • Easy mode  — `LiteRTChat(.gemma4_E2B)`: auto-download, memory-safe, GPU.
//   • FM mode    — `LiteRTLanguageModel`: an Apple Foundation Models backend
//                  (added in a later phase; needs the iOS 27 SDK).
//
// The native runtime ships as prebuilt xcframeworks attached to the official
// LiteRT-LM GitHub releases. We depend on those binary artifacts directly
// (they download cleanly over HTTPS) and vendor the official thin Swift
// wrapper under `Sources/LiteRTLM` (Apache-2.0; see NOTICE). We deliberately do
// NOT add `google-ai-edge/litert-lm` as a SwiftPM git dependency: that repo
// LFS-tracks Android/Linux/Windows prebuilt libs (`prebuilt/*/*.so` …) which
// are irrelevant to Apple platforms but make `swift package resolve` fragile
// (see upstream issue #2407). Binary targets keep the on-ramp bulletproof.

import PackageDescription

let liteRTLMVersion = "v0.20.1"

let package = Package(
  name: "swift-litert-lm",
  platforms: [
    .iOS(.v16),
    .macOS(.v13),
  ],
  products: [
    // The developer-facing library: Easy mode now, FM mode later.
    .library(name: "LiteRTFoundation", targets: ["LiteRTFoundation"]),
    // The vendored official wrapper, exposed for power users who want the raw
    // LiteRT-LM `Engine` / `Conversation` API.
    .library(name: "LiteRTLM", targets: ["LiteRTLM"]),
    .executable(name: "litert-chat", targets: ["litert-chat"]),
  ],
  targets: [
    // ── Native runtime (prebuilt, from the official LiteRT-LM releases) ──────
    .binaryTarget(
      name: "CLiteRTLM",
      url:
        "https://github.com/google-ai-edge/LiteRT-LM/releases/download/\(liteRTLMVersion)/CLiteRTLM.xcframework.zip",
      checksum: "f7f688d9e76d3648a947f1fa750b4435798fedb6aa15d02df617ead4ef5c9d28"
    ),
    .binaryTarget(
      name: "CLiteRTLM_mac",
      url:
        "https://github.com/google-ai-edge/LiteRT-LM/releases/download/\(liteRTLMVersion)/CLiteRTLM_mac.xcframework.zip",
      checksum: "218b155de9ec297c208033d53644250f535daba7f2338e7830eac4f7c8315095"
    ),

    // ── Vendored official Swift wrapper (Apache-2.0, see NOTICE) ─────────────
    .target(
      name: "LiteRTLM",
      dependencies: [
        .target(name: "CLiteRTLM", condition: .when(platforms: [.iOS])),
        .target(name: "CLiteRTLM_mac", condition: .when(platforms: [.macOS])),
      ],
      path: "Sources/LiteRTLM"
      // No linkerSettings: the vendored binaries are dynamic (an iOS dynamic
      // framework and a macOS dylib), and unsafe flags would make the package
      // unusable as a remote SwiftPM dependency.
    ),

    // ── Our layer: Easy mode + downloader + model catalog (+ FM mode later) ──
    .target(
      name: "LiteRTFoundation",
      dependencies: ["LiteRTLM"],
      path: "Sources/LiteRTFoundation"
    ),
    .executableTarget(
      name: "litert-chat",
      dependencies: [
        "LiteRTFoundation",
        .target(name: "CLiteRTLM_mac", condition: .when(platforms: [.macOS])),
      ]
    ),
  ]
)
