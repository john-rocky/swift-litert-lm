import CryptoKit
import Foundation
import LiteRTFoundation

@MainActor
final class ModelHost {
    enum LoadStatus: Sendable {
        case downloading(Double)
        case loading
    }

    private(set) var chat: LiteRTChat?
    var offlineOnly = false
    var minimumDeviceRAMOverride: Int64?

    func release() {
        chat = nil
    }

    func load(
        _ config: DemoConfig.Model,
        onStatus: @escaping @MainActor @Sendable (LoadStatus) -> Void
    ) async throws {
        // The self-test's RAM override must run before source selection or any I/O.
        if let minimumDeviceRAMOverride {
            try Self.checkMemory(minimumDeviceRAMOverride)
        }
        release()
        try config.validate()

        let catalog = try config.catalogModel()
        let fileName: String
        if let catalog {
            fileName = catalog.fileName
        } else if let name = config.fileName {
            fileName = name
        } else {
            throw DemoConfig.ConfigError.invalid("Missing fileName.")
        }

        let fm = FileManager.default
        let documents = try fm.url(
            for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let sideloaded = documents.appendingPathComponent(fileName)
        if fm.fileExists(atPath: sideloaded.path) {
            try await loadLocal(sideloaded, catalog: catalog, config: config, onStatus: onStatus)
            return
        }

        let storage = try LiteRTChat.defaultStorageDirectory()
        let destination = storage.appendingPathComponent(fileName)
        if offlineOnly {
            guard fm.fileExists(atPath: destination.path) else {
                throw LiteRTChatError.modelFileNotFound(destination)
            }
            try await loadLocal(destination, catalog: catalog, config: config, onStatus: onStatus)
            return
        }

        let progress: @Sendable (ModelDownloader.Progress) -> Void = { snapshot in
            Task { @MainActor in
                onStatus(snapshot.fraction >= 1 ? .loading : .downloading(snapshot.fraction))
            }
        }

        if let catalog {
            // When integrity fields are supplied, verify the file before engine creation.
            // The catalog initializer then reuses it and applies its normal safety gate.
            if config.sizeBytes != nil || config.sha256 != nil {
                try Self.checkMemory(catalog.minimumDeviceRAM)
                if !fm.fileExists(atPath: destination.path) {
                    onStatus(.downloading(0))
                    try await LiteRTChat.ensureModel(catalog, storageDirectory: storage, onProgress: progress)
                }
                onStatus(.loading)
                try await Self.verify(destination, config: config)
            } else {
                onStatus(fm.fileExists(atPath: destination.path) ? .loading : .downloading(0))
            }

            chat = try await LiteRTChat(
                catalog, modalities: config.requestedModalities, storageDirectory: storage,
                enableBenchmark: true, prewarm: false, onDownloadProgress: progress)
            return
        }

        if let minimum = config.minimumDeviceRAMBytes {
            try Self.checkMemory(minimum)
        }
        if !fm.fileExists(atPath: destination.path) {
            guard let repo = config.huggingFaceRepo else {
                throw DemoConfig.ConfigError.invalid("Missing huggingFaceRepo.")
            }
            var components = URLComponents()
            components.scheme = "https"
            components.host = "huggingface.co"
            components.path = "/\(repo)/resolve/\(config.revision ?? "main")/\(fileName)"
            components.queryItems = [URLQueryItem(name: "download", value: "true")]
            guard let url = components.url else {
                throw DemoConfig.ConfigError.invalid("Invalid Hugging Face model URL.")
            }
            onStatus(.downloading(0))
            try await ModelDownloader.shared.download(
                from: url, to: destination, expectedBytes: config.sizeBytes, onProgress: progress)
        }
        try await loadLocal(destination, catalog: nil, config: config, onStatus: onStatus)
    }

    private func loadLocal(
        _ url: URL,
        catalog: LiteRTModel?,
        config: DemoConfig.Model,
        onStatus: @MainActor @Sendable (LoadStatus) -> Void
    ) async throws {
        onStatus(.loading)
        if let minimum = catalog?.minimumDeviceRAM ?? config.minimumDeviceRAMBytes {
            try Self.checkMemory(minimum)
        }
        try await Self.verify(url, config: config)

        if let catalog {
            chat = try await LiteRTChat(
                modelFileURL: url,
                modalities: config.requestedModalities.intersection(catalog.supportedModalities),
                visionBackend: catalog.visionBackend,
                audioBackend: catalog.audioBackend,
                visualTokenBudget: catalog.defaultVisualTokenBudget,
                maxTokens: catalog.defaultMaxTokens,
                minimumDeviceRAM: catalog.minimumDeviceRAM,
                enableBenchmark: true, prewarm: false)
        } else {
            chat = try await LiteRTChat(
                modelFileURL: url, modalities: config.requestedModalities,
                visualTokenBudget: config.visualTokenBudget,
                maxTokens: config.maxTokens ?? 2048,
                minimumDeviceRAM: config.minimumDeviceRAMBytes,
                enableBenchmark: true, prewarm: false)
        }
    }

    private static func checkMemory(_ need: Int64) throws {
        let have = Int64(ProcessInfo.processInfo.physicalMemory)
        guard have >= need else {
            throw LiteRTChatError.insufficientMemory(haveBytes: have, needBytes: need)
        }
    }

    private nonisolated static func verify(_ url: URL, config: DemoConfig.Model) async throws {
        guard config.sizeBytes != nil || config.sha256 != nil else { return }
        try await Task.detached(priority: .utility) {
            let metadata = try url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
            if let expected = config.sizeBytes {
                guard let actual = metadata.fileSize, Int64(actual) == expected else {
                    throw IntegrityError.size(url, expected, metadata.fileSize.map { Int64($0) })
                }
            }
            guard let expected = config.sha256 else { return }

            let sidecar = url.appendingPathExtension("sha256-ok")
            // Recheck if the model was modified since the recorded pass.
            if let recorded = try? String(contentsOf: sidecar, encoding: .utf8),
               recorded.trimmingCharacters(in: .whitespacesAndNewlines) == expected,
               let fileDate = metadata.contentModificationDate,
               let markerDate = try? sidecar.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
               markerDate >= fileDate {
                return
            }

            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var hasher = SHA256()
            while let block = try handle.read(upToCount: 8 * 1024 * 1024), !block.isEmpty {
                hasher.update(data: block)
            }
            let actual = hasher.finalize().map { String(format: "%02x", Int($0)) }.joined()
            guard actual == expected else {
                throw IntegrityError.hash(url, expected, actual)
            }
            try expected.write(to: sidecar, atomically: true, encoding: .utf8)
        }.value
    }

    private enum IntegrityError: LocalizedError {
        case size(URL, Int64, Int64?)
        case hash(URL, String, String)

        var errorDescription: String? {
            switch self {
            case .size(let url, let expected, let actual):
                return "Model size mismatch for \(url.lastPathComponent). Expected \(expected) bytes, found \(actual.map { String($0) } ?? "unknown")."
            case .hash(let url, let expected, let actual):
                return "Model SHA-256 mismatch for \(url.lastPathComponent). Expected \(expected), found \(actual)."
            }
        }
    }
}
