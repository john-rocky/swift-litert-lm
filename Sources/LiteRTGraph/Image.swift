import Foundation

extension Tensor {
  public enum Layout: Sendable {
    case nhwc, nchw

    func index(_ pixel: Int, _ channel: Int, pixels: Int, channels: Int) -> Int {
      self == .nhwc ? pixel * channels + channel : channel * pixels + pixel
    }
  }

  struct ImageShape {
    let layout: Layout
    let width, height, channels: Int

    init?(_ shape: [Int], layout: Layout) {
      guard shape.count == 3 || (shape.count == 4 && shape[0] == 1) else { return nil }
      let dimensions = Array(shape.suffix(3))
      self.layout = layout
      height = dimensions[layout == .nhwc ? 0 : 1]
      width = dimensions[layout == .nhwc ? 1 : 2]
      channels = dimensions[layout == .nhwc ? 2 : 0]
      guard height > 0, width > 0, channels == 1 || channels == 3 else { return nil }
    }
  }

  private static func pixelCount(_ width: Int, _ height: Int) throws -> Int {
    guard width > 0, height > 0 else { throw TFLiteError("Expected positive image dimensions") }
    _ = try ElementType.float32.byteCount([height, width, 3])
    return width * height
  }

  init(rgba: [UInt8], width: Int, height: Int, mean: [Float], std: [Float], layout: Layout = .nhwc) throws {
    try self.init(width: width, height: height, mean: mean, std: std, layout: layout) { _ in rgba }
  }

  private init(width: Int, height: Int, mean: [Float], std: [Float], layout: Layout,
               pixels: (Int) throws -> [UInt8]) throws {
    let count = try Self.pixelCount(width, height)
    let mean = mean.count == 1 ? Array(repeating: mean[0], count: 3) : mean
    let std = std.count == 1 ? Array(repeating: std[0], count: 3) : std
    guard mean.count == 3, mean.allSatisfy(\.isFinite),
          std.count == 3, std.allSatisfy({ $0.isFinite && $0 > 0 }) else {
      throw TFLiteError("Expected one or three finite means and one or three positive finite standard deviations")
    }
    let rgba = try pixels(count)
    guard rgba.count == count * 4 else { throw TFLiteError("Expected RGBA pixels") }
    var rgb = Data(count: count * 3 * MemoryLayout<Float>.size)
    rgb.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
      for pixel in 0..<count {
        for c in 0..<3 {
          let index = layout.index(pixel, c, pixels: count, channels: 3)
          let value = (Float(rgba[pixel * 4 + c]) / 255 - mean[c]) / std[c]
          bytes.storeBytes(of: value, toByteOffset: index * MemoryLayout<Float>.size, as: Float.self)
        }
      }
    }
    let shape = layout == .nhwc ? [1, height, width, 3] : [1, 3, height, width]
    self.init(shape: shape, type: .float32, bytes: rgb)
  }

  func imageBytes(layout: Layout = .nhwc) throws -> (width: Int, height: Int, channels: Int, data: Data) {
    guard let image = ImageShape(shape, layout: layout) else {
      throw TFLiteError("Expected a single image with one or three channels in \(layout), got \(shape)")
    }
    let (width, height, channels) = (image.width, image.height, image.channels)
    return try withFloats { valueAt in
      let count = width * height
      var data = Data(count: count * channels)
      data.withUnsafeMutableBytes { (pixels: UnsafeMutableRawBufferPointer) in
        for pixel in 0..<count {
          for c in 0..<channels {
            let value = valueAt(layout.index(pixel, c, pixels: count, channels: channels))
            pixels[pixel * channels + c] = value.isNaN ? 0 : UInt8((max(0, min(1, value)) * 255).rounded())
          }
        }
      }
      return (width, height, channels, data)
    }
  }
}

#if canImport(CoreGraphics)
import CoreGraphics

extension Tensor {
  /// A CGImage has no orientation of its own. Orient it first.
  /// Stretches to the requested size in sRGB. Transparent areas become black before (byte / 255 - mean) / std.
  public init(image: CGImage, width: Int, height: Int, mean: Float = 0, std: Float = 1,
              layout: Layout = .nhwc) throws {
    try self.init(image: image, width: width, height: height, mean: [mean], std: [std], layout: layout)
  }

  /// A CGImage has no orientation of its own. Orient it before stretching to the requested size.
  /// Transparent areas become black in sRGB. Each parameter takes one value or three in RGB order.
  public init(image: CGImage, width: Int, height: Int, mean: [Float], std: [Float],
              layout: Layout = .nhwc) throws {
    try self.init(width: width, height: height, mean: mean, std: std, layout: layout) { _ in
      try Self.rgba(image, width: width, height: height)
    }
  }

  static func rgba(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
    var rgba = [UInt8](repeating: 0, count: try pixelCount(width, height) * 4)
    try rgba.withUnsafeMutableBytes { bytes in
      let format = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
      guard let space = CGColorSpace(name: CGColorSpace.sRGB),
            let context = CGContext(data: bytes.baseAddress, width: width, height: height,
              bitsPerComponent: 8, bytesPerRow: width * 4, space: space, bitmapInfo: format)
      else { throw TFLiteError("Cannot create RGB context") }
      let rect = CGRect(x: 0, y: 0, width: width, height: height)
      context.setFillColor(red: 0, green: 0, blue: 0, alpha: 1)
      context.fill(rect)
      context.draw(image, in: rect)
    }
    return rgba
  }

  /// Maps float values in 0...1 to gamma 2.2 gray or sRGB, clipping values outside the range.
  public func cgImage(layout: Layout = .nhwc) throws -> CGImage {
    let pixels = try imageBytes(layout: layout)
    let name = pixels.channels == 1 ? CGColorSpace.genericGrayGamma2_2 : CGColorSpace.sRGB
    guard let space = CGColorSpace(name: name),
          let provider = CGDataProvider(data: pixels.data as CFData),
          let image = CGImage(width: pixels.width, height: pixels.height, bitsPerComponent: 8,
            bitsPerPixel: pixels.channels * 8, bytesPerRow: pixels.channels * pixels.width,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw TFLiteError("Cannot create image from \(shape)") }
    return image
  }
}
#endif
