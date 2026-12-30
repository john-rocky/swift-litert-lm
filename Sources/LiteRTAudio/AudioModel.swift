import Foundation

/// Speech models on Hugging Face, downloaded on first use.
public enum AudioModel: Sendable {
  /// Phonon-2.5 English by Fermion Research. English. A 1.5 GB download for the GPU.
  case phonon2_5English
  /// Parakeet Ultra by Moondream. 25 European languages. A 1.3 GB download for the GPU.
  case parakeetUltra

  var repository: String {
    self == .phonon2_5English ? "Phonon-2.5-English" : "parakeet-ultra"
  }

  /// The Hugging Face commit the files are read from. Text saved with another one may differ.
  public var revision: String {
    self == .phonon2_5English
      ? "05012916deb5e402ced15123c4682a61f932ca27" : "3fb86de014c3544ac415190c3c119d74f55697f6"
  }

  var filePrefix: String {
    self == .phonon2_5English ? "phonon25en" : "parakeet_ultra"
  }

  /// The window lengths the transcriber uses, shortest first. Phonon keeps seven in one encoder file. Parakeet
  /// Ultra has one 1.2 GB encoder file per length, so every window goes through the longest.
  var buckets: [Bucket] {
    let all = [Bucket("5", 504), Bucket("7.5", 752), Bucket("10", 1000), Bucket("15", 1504),
               Bucket("20", 2000), Bucket("25", 2504), Bucket("30", 3000)]
    return self == .phonon2_5English ? all : [all[6]]
  }

  func encoderName(_ bucket: Bucket, backend: AudioBackend) -> String {
    let size = self == .phonon2_5English ? "" : "_\(bucket.label)s"
    return "\(filePrefix)_encoder\(size)_\(backend.isGPU ? "f16" : "i8").tflite"
  }

  private func estimatedBytes(_ name: String) -> Double {
    if name == "tokenizer.json" { return 1_159_960 }
    if name.contains("_decoder_") { return 17_866_768 }
    if name.contains("_mel_") { return 2_896_076 }
    if name.hasSuffix("_i8.tflite") { return 665_458_528 }
    return self == .phonon2_5English ? 1_450_788_816 : 1_243_832_704
  }

  struct Download: Sendable {
    let name: String
    let offset: Double
    let bytes: Double
    let total: Double

    func progress(_ fraction: Double) -> DownloadProgress {
      DownloadProgress(fraction: (offset + bytes * min(1, max(0, fraction))) / total)
    }
  }

  func downloads(_ names: [String]) -> [Download] {
    var seen: Set<String> = []
    let files = names.filter { seen.insert($0).inserted }
    let sizes = files.map(estimatedBytes)
    let total = sizes.reduce(0, +)
    var offset = 0.0
    return zip(files, sizes).map { name, bytes in
      defer { offset += bytes }
      return Download(name: name, offset: offset, bytes: bytes, total: total)
    }
  }
}

struct Bucket: Sendable {
  let label: String
  let melFrames: Int
  var capacity: Int { melFrames * 160 }
  init(_ label: String, _ melFrames: Int) {
    self.label = label
    self.melFrames = melFrames
  }
}

/// The processor that runs the speech encoder.
public enum AudioBackend: Sendable {
  /// Run the encoder on the GPU.
  case gpu
  /// Run the encoder on the CPU with the given number of threads.
  case cpu(threads: Int32)

  var isGPU: Bool {
    if case .gpu = self { return true }
    return false
  }

  var threads: Int32 {
    if case .cpu(let threads) = self { return threads }
    return 1
  }
}

/// Progress downloading the model files.
public struct DownloadProgress: Sendable {
  /// The estimated share of bytes downloaded, from zero to one.
  public let fraction: Double
}
