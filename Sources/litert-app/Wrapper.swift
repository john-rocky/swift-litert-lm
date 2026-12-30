import Foundation

extension String {
  func indented(_ spaces: Int) -> String {
    split(separator: "\n", omittingEmptySubsequences: false)
      .map { $0.isEmpty ? "" : String(repeating: " ", count: spaces) + $0 }.joined(separator: "\n")
  }

  var identifier: String {
    let words = split { !$0.isASCII || (!$0.isNumber && !$0.isLetter && $0 != "_") }
    let text = words.joined(separator: "_")
    if text.isEmpty || text == "_" { return "value" }
    return text.first!.isNumber ? "t_" + text : text
  }
}

struct GraphSample {
  let source: Source
  let signature: Signature
  let bundled: Bool
  var compute = ".cpu(threads: 4)"

  var initializer: String {
    if bundled {
      return """
      init() async throws {
        \(source.bundledFile.replacingOccurrences(of: "\n  ", with: "\n"))
        graph = try await TFLiteModel(contentsOf: file, compute: \(compute))
      }
      """
    }
    return """
    init(progress: @escaping @MainActor @Sendable (Double) -> Void) async throws {
      graph = try await TFLiteModel(
        repository: \(source.link!.id.literal),
        file: \(source.asset.name.literal),
        revision: \(source.revision.literal),
        compute: \(compute)
      ) { fraction in
        Task { @MainActor in progress(fraction) }
      }
    }
    """
  }

  var signatureArgument: String {
    signature.name.isEmpty ? "" : ", signature: " + signature.name.literal
  }

  var progress: String {
    bundled ? #"ProgressView("Opening model")"# : #"ProgressView("Loading model", value: progress)"#
  }

  var progressState: String {
    bundled ? "" : "@State private var progress = 0.0\n  "
  }

  var arguments: String { bundled ? "()" : " { progress = $0 }" }

  func names(for ports: [GraphPort]) -> [String] {
    var used: Set<String> = ["graph", "result", "start", "elapsed", "Tensor", "Data", "ContinuousClock", "PredictionError", "self", "Self", "super", "init", "deinit", "Type",
                             "class", "func", "var", "let", "if", "in", "return", "repeat", "default",
                             "for", "while", "switch", "case", "try", "await", "throw", "as", "is", "nil",
                             "true", "false", "any", "some", "protocol", "struct", "extension", "enum", "do",
                             "associatedtype", "import", "typealias", "static", "subscript", "where", "else",
                             "defer", "guard", "throws", "rethrows", "break", "continue", "catch", "fallthrough"]
    return ports.map { port in
      let base = port.name.identifier
      var name = base, n = 2
      while !used.insert(name).inserted {
        name = base + String(n)
        n += 1
      }
      return name
    }
  }

  func wrapper() throws -> Sample {
    let id = signature.name.identifier
    var type = signature.name.isEmpty ? "Model" : id.split(separator: "_").map {
      $0.prefix(1).uppercased() + $0.dropFirst()
    }.joined()
    if type.first?.isNumber == true { type = "Model" + type }
    if ["Self", "Any", "PredictionError", "Error", "Sendable", "ContinuousClock", "Tensor", "String", "Data", "ContentView", "TFLiteModel", "Double", "Task", "View"].contains(type) {
      type += "Model"
    }
    let inputs = names(for: signature.inputs)
    let outputs = names(for: signature.outputs)
    let parameters = inputs.map { "\($0): Tensor" }.joined(separator: ", ")
    let results = outputs.count == 1 ? "Tensor" : "(" + outputs.map { "\($0): Tensor" }.joined(separator: ", ") + ")"
    let pairs = zip(signature.inputs, inputs).map { "\($0.name.literal): \($1)" }
    let dict = pairs.isEmpty ? "[:]" : "[" + pairs.joined(separator: ", ") + "]"
    let values = outputs.count == 1 ? ["output"] : outputs
    let bindings = zip(values, signature.outputs).map { "let \($0) = result[\($1.name.literal)]" }
      .joined(separator: ",\n          ")
    let returned = values.count == 1 ? values[0] : "(" + values.joined(separator: ", ") + ")"
    let zeros = try zip(signature.inputs, inputs).map { port, name in
      "let \(name) = try Tensor(bytes: Data(count: \(try port.bytes)), type: .\(port.type), shape: \(port.shape))"
    }
    let call = inputs.map { "\($0): \($0)" }.joined(separator: ", ")
    let shapes = zip(signature.outputs, outputs).map { port, name in
      let value = outputs.count == 1 ? "result" : "result.\(name)"
      return "Output \(name) \(port.type) \\(\(value).shape)"
    }.joined(separator: "\\n")
    let given = zip(signature.inputs, inputs).map { port, name in "Input \(name) \(port.type) \(port.shape)" }.joined(separator: "\\n")
    let code = """
    import Foundation
    import LiteRTGraph

    enum PredictionError: Error { case missingOutput }

    struct \(type): Sendable {
      private let graph: TFLiteModel

    \(initializer.indented(2))

      // Read: \(signature.name.isEmpty ? "primary graph" : signature.name.oneLine) has fixed input and output shapes.
      func callAsFunction(\(parameters)) async throws -> \(results) {
        let result = try await graph.run(\(dict)\(signatureArgument))
        guard \(bindings) else {
          throw PredictionError.missingOutput
        }
        return \(returned)
      }

      func runExample() async throws -> String {
    \(zeros.joined(separator: "\n").indented(4))
        let start = ContinuousClock.now
        let result = try await self(\(call))
        let elapsed = start.duration(to: .now)
        return \"\"\"
        \(given)
        \(shapes)

        \\(graph.placement) · \\(elapsed)
        \"\"\"
      }
    }
    """
    let view = """
    import SwiftUI

    struct ContentView: View {
      \(progressState)@State private var report = ""

      var body: some View {
        VStack(spacing: 20) {
          Text("\(type)").font(.title)
          if report.isEmpty {
            \(progress)
          } else {
            ScrollView {
              Text(report).monospaced().textSelection(.enabled)
            }
          }
        }
        .padding()
        .task {
          do {
            let model = try await \(type)\(arguments)
            report = try await model.runExample()
          } catch {
            report = error.localizedDescription
          }
        }
      }
    }
    """
    return Sample(summary: "Call \(type) once with zeros and show the shapes, the time and where it ran. Put your own data into runExample().", code: code, view: view)
  }
}
