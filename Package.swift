// swift-tools-version: 5.9
//
// swift-litert-lm — LiteRT-LM on iPhone, the easy way, and as an Apple
// Foundation Models backend.
//
// This package layers two faces on top of Google's official LiteRT-LM runtime:
//   • Easy mode  — `LiteRTChat(.gemma4_E2B)`: auto-download, memory-safe, GPU.
//   • FM mode    — `LiteRTLanguageModel`: an Apple Foundation Models backend
//                  (needs the iOS 27 SDK).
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

let liteRTLMVersion = "v0.21.0"

let package = Package(
  name: "swift-litert-lm",
  platforms: [
    .iOS(.v16),
    .macOS(.v13),
  ],
  products: [
    // The developer-facing library: Easy mode and FM mode.
    .library(name: "LiteRTFoundation", targets: ["LiteRTFoundation"]),
    // The vendored official wrapper, exposed for power users who want the raw
    // LiteRT-LM `Engine` / `Conversation` API.
    .library(name: "LiteRTLM", targets: ["LiteRTLM"]),
    .library(name: "LiteRTGraph", targets: ["LiteRTGraph"]),
    // Speech to text with LiteRT.
    .library(name: "LiteRTAudio", targets: ["LiteRTAudio"]),
    .executable(name: "litert-chat", targets: ["litert-chat"]),
    .executable(name: "litert-app", targets: ["litert-app"]),
  ],
  targets: [
    // ── Native runtime (prebuilt, from the official LiteRT-LM releases) ──────
    .binaryTarget(
      name: "CLiteRTLM",
      url:
        "https://github.com/google-ai-edge/LiteRT-LM/releases/download/\(liteRTLMVersion)/CLiteRTLM.xcframework.zip",
      checksum: "1bc82b9f478bd4dff4435adf8c23ebf499aa1891c44240a79476b916c7fa5ec5"
    ),
    .binaryTarget(
      name: "CLiteRTLM_mac",
      url:
        "https://github.com/google-ai-edge/LiteRT-LM/releases/download/\(liteRTLMVersion)/CLiteRTLM_mac.xcframework.zip",
      checksum: "66eaa42dd57674203788a013d002fc6ac16da82a2608b84ebe25f98ac5da224e"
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

    // ── Our layer: Easy mode + downloader + model catalog + FM mode ──
    .target(
      name: "LiteRTFoundation",
      dependencies: ["LiteRTLM"],
      path: "Sources/LiteRTFoundation"
    ),
    // The runtime binary also exports the LiteRT graph API.
    .target(
      name: "CLiteRTGraph",
      dependencies: [
        .target(name: "CLiteRTLM", condition: .when(platforms: [.iOS])),
        .target(name: "CLiteRTLM_mac", condition: .when(platforms: [.macOS])),
      ],
      cSettings: [.headerSearchPath("private")]
    ),
    .target(name: "LiteRTGraph", dependencies: ["CLiteRTGraph", "LiteRTFoundation", "LiteRTLM"]),
    .testTarget(name: "LiteRTGraphTests", dependencies: ["LiteRTGraph", "LiteRTLM"]),
    .executableTarget(name: "litert-app", dependencies: ["LiteRTFoundation", "LiteRTGraph"]),
    .testTarget(name: "AppTests", dependencies: ["litert-app"]),
    .target(name: "LiteRTAudio", dependencies: ["LiteRTFoundation", "LiteRTGraph", "LiteRTLM"]),
    .testTarget(name: "LiteRTFoundationTests", dependencies: ["LiteRTFoundation"]),
    .testTarget(
      name: "LiteRTAudioTests",
      dependencies: ["LiteRTAudio"],
      resources: [.copy("Fixtures")]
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
