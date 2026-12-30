#if os(macOS)
import CLiteRTLM
import Darwin
import Foundation
import ImageIO
import LiteRTFoundation
import UniformTypeIdentifiers

@main
struct ChatCommand {
  static func main() async {
    let console = Console()
    let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    signal(SIGINT, SIG_IGN)
    interrupt.setEventHandler {
      console.error("Chat interrupted.")
      // The downloader records a chunk only after writing it, so the next run can resume.
      _exit(130)
    }
    interrupt.resume()
    defer { interrupt.cancel() }

    do {
      let options = try Options(CommandLine.arguments.dropFirst())
      if options.help {
        print(Options.usage)
        return
      }
      // Keep runtime diagnostics off the CLI's progress and answer streams.
      _ = litert_lm_set_min_log_level(kLiteRtLmLogSeveritySilent)
      let image = try options.imagePath.map(readImage)
      guard let firstPrompt = options.prompt ?? readLine() else { return }
      let chat = try await openChat(options.source, vision: image != nil, console: console)
      try await answer(firstPrompt, with: chat, image: image, maxTokens: options.maxTokens)
      if options.prompt == nil {
        while let prompt = readLine() {
          try await answer(prompt, with: chat, image: nil, maxTokens: options.maxTokens)
        }
      }
    } catch let error as CommandError {
      console.error(error.message)
      exit(EXIT_FAILURE)
    } catch {
      console.error("Could not generate an answer.")
      exit(EXIT_FAILURE)
    }
  }

  private static func answer(
    _ prompt: String, with chat: LiteRTChat, image: Data?, maxTokens: Int?
  ) async throws {
    for try await delta in chat.stream(prompt, image: image, maxOutputTokens: maxTokens) {
      try FileHandle.standardOutput.write(contentsOf: Data(delta.utf8))
    }
    try FileHandle.standardOutput.write(contentsOf: Data([10]))
  }

  private static func openChat(
    _ source: ModelSource, vision: Bool, console: Console
  ) async throws -> LiteRTChat {
    defer { console.finishProgress() }
    let modalities: LiteRTFoundation.Modality = vision ? .textImage : []
    let progress: @Sendable (ModelDownloader.Progress) -> Void = { console.progress($0) }

    switch source {
    case .catalog(let model):
      let directory = try modelDirectory()
      let lock = try DownloadLock(directory: directory)
      defer { lock.close() }
      do {
        return try await LiteRTChat(
          model, modalities: modalities, storageDirectory: directory,
          prewarm: false, onDownloadProgress: progress)
      } catch LiteRTChatError.insufficientMemory {
        throw CommandError("This Mac does not have enough memory to load the model.")
      } catch let error as LiteRTChatError {
        throw CommandError(error.localizedDescription)
      } catch let error as ModelLoadError {
        throw CommandError(error.localizedDescription)
      } catch let error as LiteRTLMError {
        throw CommandError("Could not load the LiteRT-LM model: \(error.localizedDescription)")
      } catch {
        throw CommandError("Could not download the model from Hugging Face.")
      }
    case .local(let path):
      return try await openLocalModel(URL(fileURLWithPath: path), modalities: modalities)
    case .huggingFace(let repo, let file):
      var sourceURL = URLComponents()
      sourceURL.scheme = "https"
      sourceURL.host = "huggingface.co"
      sourceURL.path = "/\(repo)/resolve/main/\(file)"
      sourceURL.queryItems = [URLQueryItem(name: "download", value: "true")]
      guard let downloadURL = sourceURL.url else {
        throw CommandError("Provide a Hugging Face repository and a .litertlm file with --hf.")
      }
      let directory = try modelDirectory()
        .appendingPathComponent("huggingface", isDirectory: true)
        .appendingPathComponent(repo.replacingOccurrences(of: "/", with: "@"), isDirectory: true)
      let lock = try DownloadLock(directory: directory)
      defer { lock.close() }
      let model = directory.appendingPathComponent(file)
      do {
        try await ModelDownloader.shared.download(from: downloadURL, to: model, onProgress: progress)
      } catch {
        throw CommandError("Could not download the model from Hugging Face.")
      }
      return try await openLocalModel(model, modalities: modalities)
    }
  }

  private static func modelDirectory() throws -> URL {
    do {
      return try LiteRTChat.defaultStorageDirectory()
    } catch {
      throw CommandError("Could not open the model cache directory.")
    }
  }

  private static func openLocalModel(
    _ url: URL, modalities: LiteRTFoundation.Modality
  ) async throws -> LiteRTChat {
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw CommandError("The model file does not exist.")
    }
    let file = url.resolvingSymlinksInPath()
    guard (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
      let handle = try? FileHandle(forReadingFrom: file)
    else {
      throw CommandError("Could not read the model file.")
    }
    let header: Data?
    do {
      defer { try? handle.close() }
      header = try handle.read(upToCount: 8)
    } catch {
      throw CommandError("Could not read the model file.")
    }
    guard header == Data("LITERTLM".utf8) else {
      throw CommandError("The model file is not a LiteRT-LM model.")
    }
    do {
      // Load by the given path: the runtime tells the format from the file name, and a symlink's
      // target (a Hugging Face cache blob) has no `.litertlm` extension.
      return try await LiteRTChat(modelFileURL: url, modalities: modalities, prewarm: false)
    } catch {
      // Keep the runtime's own reason: without it a load failure cannot be told apart.
      throw CommandError("Could not load the LiteRT-LM model: \(error.localizedDescription)")
    }
  }

  private static func readImage(_ path: String) throws -> Data {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
      let image = CGImageSourceCreateWithData(data as CFData, nil),
      let type = CGImageSourceGetType(image),
      [UTType.png.identifier, UTType.jpeg.identifier].contains(type as String),
      CGImageSourceGetStatus(image) == .statusComplete
    else {
      throw CommandError("Could not read a PNG or JPEG image at the given path.")
    }
    return data
  }
}

private enum ModelSource {
  case catalog(LiteRTModel)
  case local(String)
  case huggingFace(repo: String, file: String)
}

private struct Options {
  private static let repositoryCharacters = CharacterSet(
    charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._/")

  static let usage = """
    Usage: swift run litert-chat [options] [prompt]

    With no prompt, read one prompt per line from stdin until EOF.
    With no model option, download and use Gemma 4 E2B.

      --model <path>       Use a local .litertlm file.
      --hf <repo> <file>   Download a .litertlm file from Hugging Face.
      --catalog <name>     Use gemma4-e2b or qwen3-0.6b (text only).
      --image <path>       Attach a PNG or JPEG to the first prompt.
      --max-tokens <n>     Limit generated tokens per answer.
      --help               Show this help.
      --                   Treat the following argument as the prompt.
    """

  private var selectedSource: ModelSource?
  var source: ModelSource { selectedSource ?? .catalog(.gemma4_E2B) }
  var imagePath: String?
  var maxTokens: Int?
  var prompt: String?
  var help = false

  init(_ arguments: ArraySlice<String>) throws {
    var remaining = arguments
    var parseOptions = true

    func value(for option: String) throws -> String {
      guard let value = remaining.popFirst(), !value.isEmpty, !value.hasPrefix("--") else {
        throw CommandError("Provide a value for \(option).")
      }
      return value
    }

    while let arg = remaining.popFirst() {
      switch (parseOptions, arg) {
      case (true, "--help"):
        help = true
        return
      case (true, "--"):
        parseOptions = false
      case (true, "--model"):
        try select(.local(value(for: "--model")))
      case (true, "--catalog"):
        switch try value(for: "--catalog") {
        case "gemma4-e2b": try select(.catalog(.gemma4_E2B))
        case "qwen3-0.6b": try select(.catalog(.qwen3_0_6B))
        default: throw CommandError("Choose gemma4-e2b or qwen3-0.6b with --catalog.")
        }
      case (true, "--hf"):
        let repo = try value(for: "--hf")
        let file = try value(for: "--hf")
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        guard (1...2).contains(parts.count), Self.validRelativePath(repo),
          repo.unicodeScalars.allSatisfy(Self.repositoryCharacters.contains),
          file.hasSuffix(".litertlm"), Self.validRelativePath(file)
        else {
          throw CommandError("Provide a Hugging Face repository and a .litertlm file with --hf.")
        }
        try select(.huggingFace(repo: repo, file: file))
      case (true, "--image"):
        imagePath = try value(for: "--image")
      case (true, "--max-tokens"):
        guard let limit = Int32(try value(for: "--max-tokens")), limit > 0 else {
          throw CommandError("Provide a positive token count for --max-tokens.")
        }
        maxTokens = Int(limit)
      case (true, _) where arg.hasPrefix("-"):
        throw CommandError("Unknown option, see --help for usage.")
      default:
        guard prompt == nil else {
          throw CommandError("Provide one prompt argument or pass prompts on stdin.")
        }
        prompt = arg
      }
    }
  }

  private mutating func select(_ model: ModelSource) throws {
    guard selectedSource == nil else {
      throw CommandError("Choose only one model with --catalog, --model or --hf.")
    }
    selectedSource = model
  }

  private static func validRelativePath(_ path: String) -> Bool {
    path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
      !$0.isEmpty && $0 != "." && $0 != ".."
    }
  }
}

private struct CommandError: Error {
  let message: String
  init(_ message: String) { self.message = message }
}

// The downloader coordinates tasks within a process. Coordinate separate CLI
// invocations too, so they cannot write the same partial file simultaneously.
private struct DownloadLock {
  private let descriptor: Int32

  init(directory: URL) throws {
    do {
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    } catch {
      throw CommandError("Could not open the model cache directory.")
    }
    let path = directory.appendingPathComponent(".litert-chat-download.lock").path
    let fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, S_IRUSR | S_IWUSR)
    guard fd >= 0 else { throw CommandError("Could not lock the model cache.") }
    guard flock(fd, LOCK_EX) == 0 else {
      Darwin.close(fd)
      throw CommandError("Could not lock the model cache.")
    }
    descriptor = fd
  }

  func close() { _ = Darwin.close(descriptor) }
}

private final class Console: @unchecked Sendable {
  private let lock = NSLock()
  private var percent: Int?

  func progress(_ update: ModelDownloader.Progress) {
    lock.lock()
    defer { lock.unlock() }
    let next = Int(update.fraction * 100)
    guard next != percent else { return }
    write("\rDownloading model (\(next)%)")
    percent = next
  }

  func finishProgress() {
    lock.lock()
    defer { lock.unlock() }
    endProgress()
  }

  func error(_ message: String) {
    lock.lock()
    defer { lock.unlock() }
    endProgress()
    write(message + "\n")
  }

  private func endProgress() {
    guard percent != nil else { return }
    write("\n")
    percent = nil
  }

  private func write(_ text: String) {
    try? FileHandle.standardError.write(contentsOf: Data(text.utf8))
  }
}
#else
// The chat runs on macOS only. Elsewhere the target still builds, so a build of every target of the
// package (for example `swift build` with an iOS triple) does not stop here.
@main
struct ChatCommand {
  static func main() {
    print("litert-chat runs on macOS only.")
  }
}
#endif
