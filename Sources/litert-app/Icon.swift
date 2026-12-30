import Foundation

enum Icon {
  // Five columns per glyph keep the icon independent of installed fonts.
  static let glyphs: [String: [UInt8]] = [
    "A":[14,17,17,31,17,17,17], "B":[30,17,17,30,17,17,30], "C":[15,16,16,16,16,16,15],
    "D":[30,17,17,17,17,17,30], "E":[31,16,16,30,16,16,31], "F":[31,16,16,30,16,16,16],
    "G":[15,16,16,23,17,17,14], "H":[17,17,17,31,17,17,17], "I":[31,4,4,4,4,4,31],
    "J":[7,2,2,2,2,18,12], "K":[17,18,20,24,20,18,17], "L":[16,16,16,16,16,16,31],
    "M":[17,27,21,21,17,17,17], "N":[17,25,25,21,19,19,17], "O":[14,17,17,17,17,17,14],
    "P":[30,17,17,30,16,16,16], "Q":[14,17,17,17,21,18,13], "R":[30,17,17,30,20,18,17],
    "S":[15,16,16,14,1,1,30], "T":[31,4,4,4,4,4,4], "U":[17,17,17,17,17,17,14],
    "V":[17,17,17,17,17,10,4], "W":[17,17,17,21,21,27,17], "X":[17,17,10,4,10,17,17],
    "Y":[17,17,10,4,4,4,4], "Z":[31,1,2,4,8,16,31]
  ]

  static func png(letter: String) -> Data {
    let rows = glyphs[letter]!
    var pixels = Data()
    for y in 0..<1024 {
      pixels.append(0)
      for x in 0..<128 {
        let on = (232..<792).contains(y) && (39..<89).contains(x)
          && rows[(y - 232) / 80] & (16 >> ((x - 39) / 10)) != 0
        pixels.append(on ? 255 : 0)
      }
    }
    func big(_ value: UInt32) -> Data { withUnsafeBytes(of: value.bigEndian) { Data($0) } }
    func chunk(_ name: String, _ body: Data) -> Data {
      let bytes = Data(name.utf8) + body
      var crc = UInt32.max
      for byte in bytes {
        crc ^= UInt32(byte)
        for _ in 0..<8 { crc = (crc >> 1) ^ (crc & 1 == 1 ? 0xedb88320 : 0) }
      }
      return big(UInt32(body.count)) + bytes + big(~crc)
    }
    var stream = Data([0x78, 1])
    var a: UInt32 = 1, b: UInt32 = 0
    for byte in pixels {
      a = (a + UInt32(byte)) % 65521
      b = (b + a) % 65521
    }
    while !pixels.isEmpty {
      let count = min(pixels.count, 65535)
      let low = UInt8(count & 255), high = UInt8(count >> 8)
      stream += Data([count == pixels.count ? 1 : 0, low, high, ~low, ~high])
      stream += pixels.prefix(count)
      pixels.removeFirst(count)
    }
    stream += big(b << 16 | a)
    var data = Data([137,80,78,71,13,10,26,10])
    data += chunk("IHDR", big(1024) + big(1024) + Data([1,3,0,0,0]))
    data += chunk("PLTE", Data([23,61,83,147,255,220]))
    data += chunk("IDAT", stream)
    data += chunk("IEND", Data())
    return data
  }
}
