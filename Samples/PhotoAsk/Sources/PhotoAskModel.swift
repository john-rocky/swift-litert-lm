import CoreTransferable
import Darwin
import Foundation
import LiteRTFoundation
import PhotosUI
import SwiftUI
import UIKit

@MainActor
final class PhotoAskModel: ObservableObject {
    enum State: Equatable {
        case idle
        case downloading(Double)
        case loading
        case ready
        case answering
        case failed(String)

        var name: String {
            switch self {
            case .idle: return "idle"
            case .downloading: return "downloading"
            case .loading: return "loading"
            case .ready: return "ready"
            case .answering: return "answering"
            case .failed: return "failed"
            }
        }

        var isLoading: Bool {
            switch self {
            case .downloading, .loading: return true
            default: return false
            }
        }
    }

    struct Photo {
        let jpeg: Data
        let preview: UIImage
    }

    struct ItemRow: Identifiable {
        let id: Int
        let text: String
        var checked = false
    }

    @Published private(set) var config: DemoConfig?
    @Published private(set) var state: State = .idle
    @Published private(set) var photo: Photo?
    @Published var question = ""
    @Published private(set) var selectedChip: Int?
    @Published private(set) var style: DemoConfig.PromptStyle = .text
    @Published private(set) var answer = ""
    @Published private(set) var finished = false
    @Published private(set) var answerStyle: DemoConfig.PromptStyle = .text
    @Published private(set) var rows: [ItemRow] = []
    @Published private(set) var speed = ""
    @Published private(set) var message: String?
    @Published private(set) var copied = false
    @Published private(set) var preparingPhoto = false
    @Published private(set) var stopRequested = false

    let host = ModelHost()
    var modelOverride: DemoConfig.Model?
    private(set) var modelCallCount = 0

    private var activeLoad: UUID?
    private var copyReset: Task<Void, Never>?

    init() {
        do {
            try readConfig()
        } catch {
            fail(error)
        }
    }

    var canAsk: Bool {
        state == .ready && photo != nil && !preparingPhoto &&
            !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var canRetry: Bool {
        !state.isLoading && state != .answering
    }

    private func readConfig() throws {
        let loaded = try DemoConfig.load()
        config = loaded
        selectChip(loaded.defaultPrompt ?? 0)
    }

    func selectChip(_ index: Int) {
        guard let prompts = config?.prompts, prompts.indices.contains(index) else { return }
        selectedChip = index
        question = prompts[index].text
        style = prompts[index].style
    }

    func loadModel() async {
        guard canRetry else { return }
        message = nil
        let id = beginLoad()
        await finishLoad(id)
    }

    private func beginLoad() -> UUID {
        host.release()
        let id = UUID()
        activeLoad = id
        state = .loading
        return id
    }

    private func finishLoad(_ id: UUID) async {
        defer { activeLoad = nil }
        do {
            if config == nil { try readConfig() }
            guard let model = modelOverride ?? config?.model else {
                throw DemoConfig.ConfigError.missing
            }
            try await host.load(model) { [weak self] status in
                guard let self, self.activeLoad == id else { return }
                switch status {
                case .downloading(let fraction):
                    self.state = .downloading(fraction)
                case .loading:
                    self.state = .loading
                }
            }
            state = .ready
        } catch {
            fail(error)
        }
    }

    private func fail(_ error: Error) {
        let description = error.localizedDescription
        message = description
        state = .failed(description)
    }

    // PhotosPicker may return HEIC. Both the picker and self-test use setPhoto
    // to produce an orientation-correct JPEG with a bounded pixel size.
    @discardableResult
    func setPhoto(_ image: UIImage) -> Bool {
        let width = image.size.width * image.scale
        let height = image.size.height * image.scale
        guard width.isFinite, height.isFinite, width > 0, height > 0 else {
            unreadablePhoto()
            return false
        }
        let scale = min(1, 1024 / max(width, height))
        let size = CGSize(
            width: max(1, (width * scale).rounded()),
            height: max(1, (height * scale).rounded()))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let resized = UIGraphicsImageRenderer(size: size, format: format).image { context in
            UIColor.white.setFill()
            context.fill(CGRect(origin: .zero, size: size))
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        guard let jpeg = resized.jpegData(compressionQuality: 0.85) else {
            unreadablePhoto()
            return false
        }
        photo = Photo(jpeg: jpeg, preview: resized)
        clearAnswer()
        if message == "Choose a photo first." || message == "Could not read this photo." {
            message = nil
        }
        return true
    }

    func attachPhoto(_ item: PhotosPickerItem?) async {
        guard let item else { return }
        preparingPhoto = true
        defer {
            if !Task.isCancelled { preparingPhoto = false }
        }
        do {
            let data = try await item.loadTransferable(type: Data.self)
            guard !Task.isCancelled else { return }
            guard let data, let image = UIImage(data: data) else {
                unreadablePhoto()
                return
            }
            setPhoto(image)
        } catch {
            if !Task.isCancelled { unreadablePhoto() }
        }
    }

    private func unreadablePhoto() {
        photo = nil
        clearAnswer()
        message = "Could not read this photo."
    }

    func ask() async {
        guard let photo else {
            message = "Choose a photo first."
            return
        }
        let prompt = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else {
            message = "Type a question or pick one above."
            return
        }
        guard canAsk, host.chat != nil else { return }

        message = nil
        clearAnswer()
        answerStyle = style
        stopRequested = false
        state = .answering
        modelCallCount += 1
        await runTurn(prompt, jpeg: photo.jpeg)

        // runTurn's local chat reference and stream are now out of scope.
        // Release the engine first, then reload independently of the finished answer.
        let id = beginLoad()
        Task { await finishLoad(id) }
    }

    private func runTurn(_ prompt: String, jpeg: Data) async {
        do {
            guard let chat = host.chat else { return }
            for try await delta in chat.stream(prompt, image: jpeg) {
                answer += delta
            }
            guard !stopRequested else { return }
            if let benchmark = try? chat.lastBenchmark() {
                #if targetEnvironment(simulator)
                let backend = "CPU"
                #else
                let backend = "GPU"
                #endif
                speed = String(
                    format: "Decode %.0f tok/s · Prefill %.0f tok/s · %@ · %@",
                    benchmark.lastDecodeTokensPerSecond, benchmark.lastPrefillTokensPerSecond,
                    backend, Self.machineID())
            }
            if answerStyle != .text {
                rows = Self.parseRows(answer).enumerated().map { index, text in
                    ItemRow(id: index, text: text)
                }
            }
            finished = true
        } catch {
            // A stop ends the stream with an error; that is not a failure to show.
            if !stopRequested { message = error.localizedDescription }
        }
    }

    func stop() {
        guard state == .answering, !stopRequested else { return }
        stopRequested = true
        do {
            try host.chat?.cancel()
        } catch {
            message = error.localizedDescription
        }
    }

    func toggleRow(_ id: Int) {
        guard rows.indices.contains(id) else { return }
        rows[id].checked.toggle()
    }

    func copyAnswer() {
        let text = finished && answerStyle != .text
            ? rows.map(\.text).joined(separator: "\n")
            : answer
        UIPasteboard.general.string = text
        copied = true
        copyReset?.cancel()
        copyReset = Task {
            do {
                try await Task.sleep(nanoseconds: 1_500_000_000)
                copied = false
            } catch {
                // A newer copy operation owns the label.
            }
        }
    }

    private func clearAnswer() {
        answer = ""
        finished = false
        rows = []
        speed = ""
        copied = false
        copyReset?.cancel()
    }

    static func parseRows(_ answer: String) -> [String] {
        var lines = answer.components(separatedBy: .newlines).map { line in
            line.replacingOccurrences(of: "**", with: "")
                .replacingOccurrences(of: "__", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .replacingOccurrences(
                    of: #"^(?:(?:[-*•+]|[0-9]+[.)])(?:\s+|$)|\[[ xX]\]\s*)+"#,
                    with: "", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }.filter { !$0.isEmpty }
        if lines.first?.hasSuffix(":") == true {
            lines.removeFirst()
        }
        return lines
    }

    private static func machineID() -> String {
        var info = utsname()
        guard uname(&info) == 0 else { return "unknown" }
        return withUnsafeBytes(of: &info.machine) { bytes in
            String(decoding: bytes.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
