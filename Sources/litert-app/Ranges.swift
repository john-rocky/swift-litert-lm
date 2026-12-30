import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

let malformed = Problem("Incomplete or invalid TFLite file, choose a complete TFL3 export.")

// Decide from the headers so a server ignoring Range cannot send the whole model.
private final class RangeRequest: NSObject, URLSessionDataDelegate, @unchecked Sendable {
  let range: Range<Int>
  let done = DispatchSemaphore(value: 0)
  var bytes = Data()
  var length: Int?
  var resolved: URL?
  var failure: Error?

  init(_ range: Range<Int>) { self.range = range }

  func load(_ url: URL, _ configuration: URLSessionConfiguration) throws -> (Data, Int) {
    var request = URLRequest(url: url)
    request.setValue("bytes=\(range.lowerBound)-\(range.upperBound - 1)", forHTTPHeaderField: "Range")
    request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    defer { session.invalidateAndCancel() }
    session.dataTask(with: request).resume()
    done.wait()
    if let failure { throw failure }
    guard let length, bytes.count == min(length, range.upperBound) - range.lowerBound else { throw malformed }
    return (bytes, length)
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                  completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
    let http = response as? HTTPURLResponse
    guard let http, http.statusCode == 206,
          let header = http.value(forHTTPHeaderField: "Content-Range"),
          let suffix = header.split(separator: "/").last, let total = Int(suffix),
          total > range.lowerBound, total <= Int.max / 2,
          header == "bytes \(range.lowerBound)-\(min(range.upperBound, total) - 1)/\(total)" else {
      let status = http?.statusCode ?? 0
      failure = Problem("The server answered \(status) to a request for a part of the model, try again or pass a local file.")
      completionHandler(.cancel)
      return
    }
    length = total
    resolved = http.url
    completionHandler(.allow)
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    guard bytes.count + data.count <= range.count else {
      failure = malformed
      dataTask.cancel()
      return
    }
    bytes.append(data)
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    if failure == nil { failure = error }
    done.signal()
  }
}

final class Ranges {
  private let block = 16384
  private let configuration: URLSessionConfiguration
  private let file: FileHandle?
  private let url: URL
  private var direct: URL?
  private var cache = [Int: Data]()
  private(set) var size = 0
  private(set) var transferred = 0

  init(_ url: URL, expected: Int? = nil, configuration: URLSessionConfiguration = .ephemeral) throws {
    self.url = url
    self.configuration = configuration
    if url.isFileURL {
      let handle = try FileHandle(forReadingFrom: url)
      file = handle
      size = Int(try handle.seekToEnd())
    } else {
      file = nil
      let (data, length) = try fetch(0..<block)
      cache[0] = data
      size = length
      transferred = data.count
    }
    guard size >= 12, size <= Int.max / 2, expected == nil || size == expected else { throw malformed }
  }

  // Later parts go straight to the address the first one led to. A part that fails is asked for again.
  private func fetch(_ range: Range<Int>) throws -> (Data, Int) {
    for pause in [1.0, 4.0] {
      let request = RangeRequest(range)
      if let part = try? request.load(direct ?? url, configuration) {
        direct = request.resolved
        return part
      }
      direct = nil
      Thread.sleep(forTimeInterval: pause)
    }
    return try RangeRequest(range).load(url, configuration)
  }

  func check(_ offset: Int, _ count: Int) throws {
    guard offset >= 0, count >= 0, offset <= size - count else { throw malformed }
  }

  var local: Bool { file != nil }

  private func page(_ start: Int) throws -> Data {
    if let data = cache[start] { return data }
    guard local || transferred < 8 * 1024 * 1024 else {
      throw Problem("The model metadata exceeds 8 MB, try a smaller export.")
    }
    let end = min(size, start + block)
    let data: Data
    if let file {
      try file.seek(toOffset: UInt64(start))
      data = try file.read(upToCount: end - start) ?? Data()
    } else {
      let (part, total) = try fetch(start..<end)
      guard total == size else { throw malformed }
      data = part
    }
    guard data.count == end - start else { throw malformed }
    if local && cache.count >= 512 { cache.removeAll(keepingCapacity: true) }
    cache[start] = data
    transferred += data.count
    return data
  }

  func data(_ offset: Int, _ count: Int) throws -> Data {
    try check(offset, count)
    var bytes = Data()
    while bytes.count < count {
      let pos = offset + bytes.count
      let index = pos % block
      let part = try page(pos - index)
      bytes.append(part[index..<min(part.count, index + count - bytes.count)])
    }
    return bytes
  }

  func read<T: FixedWidthInteger>(_ type: T.Type, _ offset: Int) throws -> T {
    let width = MemoryLayout<T>.size
    try check(offset, width)
    let index = offset % block
    if index + width > block {
      return try data(offset, width).withUnsafeBytes { $0.loadUnaligned(as: T.self).littleEndian }
    }
    return try page(offset - index).withUnsafeBytes {
      $0.loadUnaligned(fromByteOffset: index, as: T.self).littleEndian
    }
  }
}
