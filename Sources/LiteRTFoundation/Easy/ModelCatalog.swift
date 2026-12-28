// swift-litert-lm — model catalog
//
// A small, memory-aware registry of LiteRT-LM models that Easy mode knows how
// to download and run safely on iPhone. The point of the catalog is that a
// developer picks a case (`.gemma4_E2B`) and the package owns every
// device-safety decision — which file to fetch, how much RAM it needs, and a
// conservative vision-token budget that keeps the GPU working set under the
// jetsam ceiling.

import Foundation
import LiteRTLM

/// Which multimodal towers to initialize alongside the text decoder.
///
/// Each enabled tower costs memory and adds to engine init time, so Easy mode
/// only spins up what you ask for. Text generation is always available.
public struct Modality: OptionSet, Sendable {
  public let rawValue: Int
  public init(rawValue: Int) { self.rawValue = rawValue }

  /// Image understanding (vision tower). Gemma 4 E2B supports this on iOS.
  public static let vision = Modality(rawValue: 1 << 0)
  /// Audio understanding (Conformer tower).
  public static let audio = Modality(rawValue: 1 << 1)

  /// Text + image — the default for the 10-minute on-ramp.
  public static let textImage: Modality = [.vision]
  /// Text + image + audio.
  public static let all: Modality = [.vision, .audio]
}

/// A LiteRT-LM model Easy mode can download and run.
///
/// The catalog is intentionally tiny and curated for on-device safety rather
/// than being a mirror of every file on Hugging Face.
public enum LiteRTModel: String, CaseIterable, Sendable {
  /// Gemma 4 E2B (instruction-tuned), multimodal. The default hero model:
  /// ~2.5 GB on disk, comfortably under the iPhone jetsam ceiling, and the
  /// E2B variant whose vision path actually works on iOS.
  case gemma4_E2B

  /// Qwen3 0.6B, text only. Licensed under `apache-2.0` with ungated access.
  /// The model can emit a thinking block before its answer.
  /// On an iPhone 18 Pro with LiteRT-LM v0.20.1, the file loaded through
  /// `LiteRTChat(modelFileURL:)` answered two turns in one chat, a turn in a
  /// new chat, and a turn in a new chat after cancellation.
  case qwen3_0_6B

  // MARK: Download coordinates

  /// Hugging Face repository id hosting the `.litertlm` file.
  public var huggingFaceRepo: String {
    switch self {
    case .gemma4_E2B: return "litert-community/gemma-4-E2B-it-litert-lm"
    case .qwen3_0_6B: return "litert-community/Qwen3-0.6B"
    }
  }

  /// The `.litertlm` filename to fetch. We pick the generic mobile build; the
  /// vendor-tagged files (`*_Google_Tensor_G5`, `*_qualcomm_*`, `*_intel_*`)
  /// target specific NPUs and are not the right choice for Apple GPU.
  public var fileName: String {
    switch self {
    case .gemma4_E2B: return "gemma-4-E2B-it.litertlm"
    case .qwen3_0_6B: return "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm"
    }
  }

  /// The Hugging Face commit the file is read from. The file behind a branch can be replaced; this one stays the same.
  public var revision: String {
    switch self {
    case .gemma4_E2B: return "ee5aff3ceb300961612fa38b314dd4ff8dfabea0"
    case .qwen3_0_6B: return "2670e142a0d16a1b685be6604e5b4f2b31a826d7"
    }
  }

  /// Size of the file in bytes. The download uses it when the server doesn't report a length, so it must be exact.
  public var approximateBytes: Int64 {
    switch self {
    case .gemma4_E2B: return 2_481_831_936
    case .qwen3_0_6B: return 343_490_560
    }
  }

  // MARK: Device-safety defaults

  /// Extra modalities this model can serve. An empty set means text only.
  public var supportedModalities: Modality {
    switch self {
    case .gemma4_E2B: return .all
    case .qwen3_0_6B: return []
    }
  }

  /// Extra modalities Easy mode enables by default, alongside text.
  public var defaultModalities: Modality {
    switch self {
    case .gemma4_E2B: return .textImage
    case .qwen3_0_6B: return []
    }
  }

  /// Backend used only when a supported vision tower is enabled.
  /// On iOS, Gemma uses CPU/XNNPACK for vision because the Metal GPU delegate
  /// fails to prepare the encoder's STABLEHLO_COMPOSITE op. The encoder's
  /// ~224 MB graph runs once per image. Verified on device (G0).
  public var visionBackend: Backend {
    switch self {
    case .gemma4_E2B, .qwen3_0_6B: return .cpu()
    }
  }

  /// Backend used only when a supported audio tower is enabled.
  /// Gemma 4 E2B's audio encoder is *CPU-constrained*
  /// in the `.litertlm` (section_backend_constraint: cpu) — passing GPU makes the
  /// engine refuse to initialize. Verified on device (G0).
  public var audioBackend: Backend {
    switch self {
    case .gemma4_E2B, .qwen3_0_6B: return .cpu()
    }
  }

  /// A conservative ceiling on the sum of input+output tokens (KV-cache size).
  /// For Qwen3 0.6B, 2,048 matches the local-file initializer's default and
  /// leaves room for short turns and thinking tokens while limiting KV-cache size.
  public var defaultMaxTokens: Int {
    switch self {
    case .gemma4_E2B, .qwen3_0_6B: return 2048
    }
  }

  /// Default per-image visual-token budget. Gemma 4 accepts 70/140/280/560/1120;
  /// 280 is a balanced default that caps vision memory without gutting quality.
  /// (See https://ai.google.dev/gemma/docs/capabilities/vision#variable-resolution)
  public var defaultVisualTokenBudget: Int32? {
    switch self {
    case .gemma4_E2B: return 280
    case .qwen3_0_6B: return nil
    }
  }

  /// Minimum physical RAM (bytes) we consider safe to load this model on.
  /// For Qwen3 0.6B, the 2 GB cutoff leaves headroom for the app and OS. The cutoff
  /// is a conservative default.
  public var minimumDeviceRAM: Int64 {
    switch self {
    case .gemma4_E2B: return 7_000_000_000  // ~ comfortably above the 2.5 GB weights + working set
    case .qwen3_0_6B: return 2_000_000_000
    }
  }

  /// The HF `resolve` URL for the model file (single-file download).
  public var downloadURL: URL {
    URL(string: "https://huggingface.co/\(huggingFaceRepo)/resolve/\(revision)/\(fileName)?download=true")!
  }
}
