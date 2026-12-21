// DemoConfig.json schema:
// title: String — screen title.
// model:
//   catalog: String? — LiteRTModel raw value; when present, HF coordinates are ignored.
//   huggingFaceRepo: String? — repository, required without catalog.
//   fileName: String? — .litertlm filename, required without catalog.
//   revision: String? — HF revision, defaults to "main".
//   sizeBytes: Int64? — expected file size.
//   sha256: String? — lowercase hex; a matching <file>.sha256-ok records verification.
//   modalities: "text" | "textImage" | "all" — defaults to "textImage".
//   minimumDeviceRAMBytes: Int64? — minimum physical RAM for a custom model.
//   visualTokenBudget: Int32? — per-image visual token budget for a custom model.
//   maxTokens: Int? — custom-model context budget, defaults to 2048.
// prompts: [{ label: String, text: String, style: "text" | "lines" | "checklist" }]
// defaultPrompt: Int? — index of the initial prompt, defaults to 0.
// Catalog models use their own runtime settings.

import Foundation
import LiteRTFoundation

struct DemoConfig: Codable, Sendable {
    enum PromptStyle: String, Codable, Sendable {
        case text, lines, checklist
    }

    enum Modalities: String, Codable, Sendable {
        case text, textImage, all

        var value: LiteRTFoundation.Modality {
            switch self {
            case .text: return []
            case .textImage: return .textImage
            case .all: return .all
            }
        }
    }

    struct Model: Codable, Sendable {
        var catalog: String? = nil
        var huggingFaceRepo: String? = nil
        var fileName: String? = nil
        var revision: String? = nil
        var sizeBytes: Int64? = nil
        var sha256: String? = nil
        var modalities: Modalities? = nil
        var minimumDeviceRAMBytes: Int64? = nil
        var visualTokenBudget: Int32? = nil
        var maxTokens: Int? = nil

        var requestedModalities: LiteRTFoundation.Modality {
            (modalities ?? .textImage).value
        }

        func catalogModel() throws -> LiteRTModel? {
            guard let catalog else { return nil }
            guard let model = LiteRTModel(rawValue: catalog) else {
                throw ConfigError.invalid("Unknown catalog model \"\(catalog)\".")
            }
            return model
        }

        func validate() throws {
            if try catalogModel() == nil {
                guard let repo = huggingFaceRepo, !repo.isEmpty,
                      let fileName, !fileName.isEmpty,
                      fileName == (fileName as NSString).lastPathComponent,
                      fileName.hasSuffix(".litertlm") else {
                    throw ConfigError.invalid("Specify a Hugging Face repository and a .litertlm fileName.")
                }
                if let revision, revision.isEmpty {
                    throw ConfigError.invalid("revision must not be empty.")
                }
            }
            if let sizeBytes, sizeBytes <= 0 {
                throw ConfigError.invalid("sizeBytes must be positive.")
            }
            if let sha256, sha256.range(of: "^[0-9a-f]{64}$", options: .regularExpression) == nil {
                throw ConfigError.invalid("sha256 must be 64 lowercase hexadecimal characters.")
            }
            if let minimumDeviceRAMBytes, minimumDeviceRAMBytes < 0 {
                throw ConfigError.invalid("minimumDeviceRAMBytes must be nonnegative.")
            }
            if let visualTokenBudget, visualTokenBudget <= 0 {
                throw ConfigError.invalid("visualTokenBudget must be positive.")
            }
            if let maxTokens, maxTokens <= 0 {
                throw ConfigError.invalid("maxTokens must be positive.")
            }
        }
    }

    struct Prompt: Codable, Sendable {
        let label: String
        let text: String
        let style: PromptStyle
    }

    let title: String
    let model: Model
    let prompts: [Prompt]
    let defaultPrompt: Int?

    static func load(from bundle: Bundle = .main) throws -> DemoConfig {
        guard let url = bundle.url(forResource: "DemoConfig", withExtension: "json") else {
            throw ConfigError.missing
        }
        let config: DemoConfig
        do {
            config = try JSONDecoder().decode(DemoConfig.self, from: Data(contentsOf: url))
        } catch {
            throw ConfigError.invalid(String(describing: error))
        }
        try config.model.validate()
        if let index = config.defaultPrompt, !config.prompts.indices.contains(index) {
            throw ConfigError.invalid("defaultPrompt is outside the prompts array.")
        }
        return config
    }

    enum ConfigError: LocalizedError {
        case missing
        case invalid(String)

        var errorDescription: String? {
            switch self {
            case .missing: return "DemoConfig.json is missing from the app bundle."
            case .invalid(let reason): return "Invalid DemoConfig.json. \(reason)"
            }
        }
    }
}
