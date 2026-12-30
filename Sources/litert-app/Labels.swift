import Foundation

extension Ranges {
  // TFLite associated files use a ZIP directory at the end of the FlatBuffer.
  func labels() throws -> [String] {
    guard size >= 22 else { return [] }
    let start = max(0, size - 65557)
    let tail = try data(start, size - start)
    guard let end = tail.range(of: Data([80,75,5,6]), options: .backwards)?.lowerBound,
          end + 22 <= tail.count else { return [] }
    func short(_ offset: Int) throws -> Int { Int(try read(UInt16.self, offset)) }
    func word(_ offset: Int) throws -> Int { Int(try read(UInt32.self, offset)) }
    var cursor = try start + end - word(start + end + 12)
    let base = try cursor - word(start + end + 16)
    var fallback: [String] = []
    for _ in 0..<(try short(start + end + 10)) {
      guard try word(cursor) == 0x02014b50 else { throw malformed }
      let length = try short(cursor + 28)
      let name = String(decoding: try data(cursor + 46, length), as: UTF8.self).lowercased()
      let entry = cursor
      cursor += try 46 + length + short(entry + 30) + short(entry + 32)
      guard name.hasSuffix(".txt"), !name.contains("vocab") else { continue }
      let local = try base + word(entry + 42)
      guard try word(local) == 0x04034b50 else { throw malformed }
      let offset = try local + 30 + short(local + 26) + short(local + 28)
      let count = try word(entry + 20), size = try word(entry + 24)
      guard count <= 2_000_000, size <= 2_000_000 else { continue }
      var payload = try data(offset, count)
      switch try short(entry + 10) {
      case 0: break
      case 8:
        var inflater = Deflate(input: payload)
        payload = try inflater.expand(limit: size)
      default: continue
      }
      guard payload.count == size, let text = String(data: payload, encoding: .utf8) else { continue }
      let lines = text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
      if name.contains("label") || name.contains("class") { return lines }
      fallback = lines
    }
    return fallback
  }
}

// ZIP method 8 uses raw DEFLATE, without a zlib header.
private struct Deflate {
  let input: Data
  var bit = 0

  mutating func bits(_ n: Int) throws -> Int {
    guard bit + n <= input.count * 8 else { throw malformed }
    var value = 0
    for i in 0..<n {
      value |= Int(input[bit / 8] >> (bit % 8) & 1) << i
      bit += 1
    }
    return value
  }

  struct Huffman {
    var symbols = [Int: Int]()
    init(_ widths: [Int]) throws {
      var code = 0
      for width in 1...15 {
        code <<= 1
        for (symbol, length) in widths.enumerated() where width == length {
          guard code < 1 << width else { throw malformed }
          symbols[(1 << width) | code] = symbol
          code += 1
        }
      }
    }
  }

  mutating func decode(_ tree: Huffman) throws -> Int {
    var key = 1
    for _ in 1...15 {
      key = try (key << 1) | bits(1)
      if let value = tree.symbols[key] { return value }
    }
    throw malformed
  }

  mutating func trees(_ kind: Int) throws -> (Huffman, Huffman) {
    if kind == 1 {
      let widths = (0..<288).map { $0 < 144 ? 8 : $0 < 256 ? 9 : $0 < 280 ? 7 : 8 }
      return try (Huffman(widths), Huffman([Int](repeating: 5, count: 32)))
    }
    guard kind == 2 else { throw malformed }
    let literals = try 257 + bits(5), distances = try 1 + bits(5)
    let order = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15]
    var lengths = [Int](repeating: 0, count: 19)
    for i in try order.prefix(4 + bits(4)) { lengths[i] = try bits(3) }
    let tree = try Huffman(lengths)
    var widths = [Int]()
    while widths.count < literals + distances {
      let symbol = try decode(tree)
      if symbol < 16 { widths.append(symbol); continue }
      let count = try symbol == 18 ? bits(7) + 11 : bits(symbol == 16 ? 2 : 3) + 3
      widths += Array(repeating: symbol == 16 ? widths.last ?? 0 : 0, count: count)
    }
    guard widths.count == literals + distances else { throw malformed }
    return try (Huffman(Array(widths.prefix(literals))), Huffman(Array(widths.suffix(distances))))
  }

  mutating func expand(limit: Int) throws -> Data {
    var output = Data()
    var last = false
    repeat {
      last = try bits(1) == 1
      let kind = try bits(2)
      if kind == 0 {
        bit = (bit + 7) & ~7
        let n = try bits(16)
        guard try bits(16) == 65535 - n, output.count + n <= limit else { throw malformed }
        for _ in 0..<n { output.append(try UInt8(bits(8))) }
        continue
      }
      let (literal, distance) = try trees(kind)
      while true {
        let symbol = try decode(literal)
        if symbol == 256 { break }
        guard output.count < limit, symbol <= 285 else { throw malformed }
        if symbol < 256 { output.append(UInt8(symbol)); continue }
        let bases = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258]
        let n = try bases[symbol - 257] + bits(symbol == 285 ? 0 : max(0, (symbol - 261) / 4))
        let d = try decode(distance)
        let extra = max(0, d / 2 - 1)
        let back = try d < 4 ? d + 1 : ((2 + d % 2) << extra) + 1 + bits(extra)
        guard back <= output.count, output.count + n <= limit else { throw malformed }
        for _ in 0..<n { output.append(output[output.count - back]) }
      }
    } while !last
    return output
  }
}
