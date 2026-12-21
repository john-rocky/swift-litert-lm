import Darwin
import Foundation
import LiteRTFoundation
import UIKit

@MainActor
final class SelfTest {
    enum TestCase: String {
        case answer
        case noPhoto = "no-photo"
        case emptyQuestion = "empty-question"
        case missingModel = "missing-model"
        case lowMemory = "low-memory"
        case twoAsks = "two-asks"
        case unknown
    }

    private struct Record: Encodable {
        let testCase: String
        let pass: Bool
        let state: String
        let message: String
        let answer: String
        let rows: [String]
        let speed: String
        let elapsedSeconds: TimeInterval
        let footprintBytes: Int64

        enum CodingKeys: String, CodingKey {
            case testCase = "case"
            case pass, state, message, answer, rows, speed, elapsedSeconds, footprintBytes
        }
    }

    private let model: PhotoAskModel
    private let testCase: TestCase
    private let started = ProcessInfo.processInfo.systemUptime
    private var reported = false

    init(model: PhotoAskModel, testCase: TestCase) {
        self.model = model
        self.testCase = testCase
    }

    static func launchCase() -> TestCase? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "-PhotoAskSelfTest") else { return nil }
        guard arguments.indices.contains(index + 1) else { return .unknown }
        return TestCase(rawValue: arguments[index + 1]) ?? .unknown
    }

    func run() async {
        log("START \(testCase.rawValue)")
        // An independent task can report a timeout even if a model load or
        // generation is still awaiting the native runtime.
        let watchdog = Task {
            do {
                try await Task.sleep(nanoseconds: 900_000_000_000)
                report(pass: false, message: "timeout")
            } catch {
                // The case finished before its deadline.
            }
        }
        defer { watchdog.cancel() }

        switch testCase {
        case .answer, .twoAsks:
            await testAnswers(twice: testCase == .twoAsks)

        case .noPhoto:
            model.selectChip(0)
            await model.ask()
            report(pass: model.message == "Choose a photo first." && model.modelCallCount == 0)

        case .emptyQuestion:
            guard model.setPhoto(Self.whiteboard()) else {
                report(pass: false)
                return
            }
            model.selectChip(0)
            model.question = "   "
            await model.ask()
            report(pass: model.message == "Type a question or pick one above." && model.modelCallCount == 0)

        case .missingModel:
            model.modelOverride = DemoConfig.Model(
                huggingFaceRepo: "litert-community/does-not-exist",
                fileName: "does-not-exist.litertlm")
            model.host.offlineOnly = true
            await model.loadModel()
            do {
                let url = try LiteRTChat.defaultStorageDirectory()
                    .appendingPathComponent("does-not-exist.litertlm")
                let expected = LiteRTChatError.modelFileNotFound(url).localizedDescription
                report(pass: model.state == .failed(expected) && model.message == expected)
            } catch {
                report(pass: false, message: error.localizedDescription)
            }

        case .lowMemory:
            let need: Int64 = 1_000_000_000_000
            model.host.minimumDeviceRAMOverride = need
            let expected = LiteRTChatError.insufficientMemory(
                haveBytes: Int64(ProcessInfo.processInfo.physicalMemory), needBytes: need).localizedDescription
            await model.loadModel()
            report(pass: model.state == .failed(expected) && model.message == expected)

        case .unknown:
            report(pass: false, message: "Unknown self-test case.")
        }
    }

    private func testAnswers(twice: Bool) async {
        guard model.setPhoto(Self.whiteboard()) else {
            report(pass: false)
            return
        }
        model.selectChip(0)
        await model.loadModel()
        guard !reported, model.state == .ready else {
            report(pass: false)
            return
        }

        log("Ready; asking chip 0")
        await model.ask()
        guard !reported, model.finished, model.message == nil, model.modelCallCount == 1 else {
            report(pass: false)
            return
        }
        log("First answer finished with \(model.rows.count) rows")

        if !twice {
            report(pass: model.rows.count >= 2)
            return
        }

        // The second Ask must wait for the fresh engine, with the same photo.
        while model.state.isLoading && !reported {
            do {
                try await Task.sleep(nanoseconds: 200_000_000)
            } catch {
                report(pass: false, message: "Self-test interrupted.")
                return
            }
        }
        guard !reported, model.state == .ready, model.message == nil else {
            report(pass: false)
            return
        }
        model.selectChip(2)
        log("Reloaded; asking chip 2")
        await model.ask()
        report(pass: model.finished && model.message == nil &&
               model.rows.count >= 2 && model.modelCallCount == 2)
    }

    private func report(pass: Bool, message: String? = nil) {
        guard !reported else { return }
        reported = true
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        let timedOut = elapsed >= 900
        let record = Record(
            testCase: testCase.rawValue,
            pass: pass && !timedOut,
            state: model.state.name,
            message: timedOut ? "timeout" : (message ?? model.message ?? ""),
            answer: model.answer,
            rows: model.rows.map(\.text),
            speed: model.speed,
            elapsedSeconds: elapsed,
            footprintBytes: LiteRTChat.memoryFootprintBytes())
        do {
            let documents = try FileManager.default.url(
                for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            let url = documents.appendingPathComponent("selftest-\(testCase.rawValue).json")
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(record).write(to: url, options: .atomic)
            log("Wrote \(url.path)")
            log("RESULT \(testCase.rawValue) \(record.pass ? "PASS" : "FAIL")")
        } catch {
            log("Could not write self-test result: \(error.localizedDescription)")
            log("RESULT \(testCase.rawValue) FAIL")
        }
    }

    private func log(_ message: String) {
        print("PHOTOASK \(message)")
        fflush(stdout)
    }

    private static func whiteboard() -> UIImage {
        let size = CGSize(width: 1024, height: 768)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            UIColor.white.setFill()
            context.fill(CGRect(origin: .zero, size: size))

            UIColor(white: 0.86, alpha: 1).setStroke()
            let border = UIBezierPath(
                roundedRect: CGRect(x: 24, y: 24, width: 976, height: 720), cornerRadius: 18)
            border.lineWidth = 8
            border.stroke()

            let base = UIFont.systemFont(ofSize: 58, weight: .medium)
            let rounded = base.fontDescriptor.withDesign(.rounded) ?? base.fontDescriptor
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont(descriptor: rounded, size: 58),
                .foregroundColor: UIColor(red: 0.06, green: 0.17, blue: 0.38, alpha: 1)
            ]
            let lines = ["Water the plants", "Call the plumber", "Send the report by Friday"]
            for (index, line) in lines.enumerated() {
                (line as NSString).draw(
                    at: CGPoint(x: 82, y: 146 + CGFloat(index) * 180),
                    withAttributes: attributes)
            }
        }
    }
}
