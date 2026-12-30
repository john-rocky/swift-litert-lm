import Foundation

protocol GraphSignature {
  func write(_ names: [String], _ value: Int32) throws
  func write(_ names: [String], _ values: ArraySlice<Float>) throws
  func read(_ names: [String], into values: inout [Float]) throws
  func run() throws
}

private struct MelWindow: Sendable {
  let position: WindowPosition
  let bucket: Bucket
  let features: [Float]
  let mask: [Float]
  let frames: Int
  let loudness: Loudness
}

private struct EncodedWindow: Sendable {
  let position: WindowPosition
  let values: [Float]
  let frames: Int
  let loudness: Loudness
}

/// Each stage of the pipeline has its own graphs. `turn` keeps two streams from using them at once.
final class LoadedGraphs: @unchecked Sendable {
  let turn = Turn()
  let mel = GraphCache()
  let encoder = GraphCache()
  let decoder = GraphCache()
}

extension Transcriber {
  func graphTranscription(
    preparing: Bool = false, source: @escaping @Sendable () async throws -> WindowReader
  ) -> TranscriptionStream {
    transcriptionStream(source: source, makeMel: {
      let buckets = model.buckets
      return { window -> MelWindow in
        // A peak below -90 dBFS is about one 16-bit step, well below phone microphone noise.
        guard window.samples.count >= WindowReader.minimum,
              preparing || window.samples.contains(where: { abs($0) >= 0.000031623 }) else {
          return MelWindow(
            position: window.position, bucket: buckets[0], features: [], mask: [], frames: 0, loudness: Loudness())
        }
        guard let bucket = buckets.first(where: { $0.capacity >= window.samples.count }),
              let url = melURLs[bucket.label] else {
          throw AudioError.message("Missing mel graph for a window of \(window.samples.count) samples")
        }
        let mel = try graphs.mel.open(url, backend: .cpu(threads: 2))
        var audio = window.samples
        audio.append(contentsOf: repeatElement(0, count: bucket.capacity - audio.count))
        try mel.write(["audio", "args_0"], audio[...])
        try mel.write(["n_valid", "valid", "num_samples", "args_1"], Int32(window.samples.count))
        try mel.run()
        var features = [Float](repeating: 0, count: 128 * bucket.melFrames)
        var mask = [Float](repeating: 0, count: bucket.melFrames)
        var frameMask = [Float](repeating: 0, count: bucket.melFrames / 8)
        try mel.read(["features"], into: &features)
        try mel.read(["mel_mask"], into: &mask)
        try mel.read(["frame_mask"], into: &frameMask)
        let frames = frameMask.reduce(0) { $0 + ($1 > 0.5 ? 1 : 0) }
        return MelWindow(
          position: window.position, bucket: bucket, features: features, mask: mask, frames: frames,
          loudness: Loudness(window.samples))
      }
    }, makeEncoder: {
      return { (window: MelWindow) -> EncodedWindow in
        guard window.frames > 0 else {
          return EncodedWindow(position: window.position, values: [], frames: 0, loudness: window.loudness)
        }
        let bucket = window.bucket
        guard let url = encoderURLs[bucket.label] else {
          throw AudioError.message("Missing encoder for bucket \(bucket.label)")
        }
        let key = model == .phonon2_5English ? "enc\(bucket.label)" : nil
        let encoder = try graphs.encoder.open(url, key: key, backend: backend)
        try encoder.write(["features", "args_0"], window.features[...])
        try encoder.write(["mel_mask", "args_1"], window.mask[...])
        try encoder.run()
        var values = [Float](repeating: 0, count: bucket.melFrames / 8 * TDT.rowWidth)
        try encoder.read(["enc", "output_0"], into: &values)
        return EncodedWindow(
          position: window.position, values: values, frames: window.frames, loudness: window.loudness)
      }
    }, makeDecoder: {
      return { (window: EncodedWindow) in
        guard window.frames > 0 else { return window.position.segment() }
        let predict = try graphs.decoder.open(decoderURL, key: "predict", backend: .cpu(threads: 1))
        let joint = try graphs.decoder.open(decoderURL, key: "joint", backend: .cpu(threads: 1))
        var h = [Float](repeating: 0, count: 2 * TDT.rowWidth)
        var c = h
        var decOut = [Float](repeating: 0, count: TDT.rowWidth)
        var logits = [Float](repeating: 0, count: TDT.logitCount)
        let emissions = try TDT.decode(frames: window.frames, predict: { token in
          try predict.write(["token", "args_0"], Int32(token))
          try predict.write(["h", "args_1"], h[...])
          try predict.write(["c", "args_2"], c[...])
          try predict.run()
          try predict.read(["dec_out", "output_0"], into: &decOut)
          try predict.read(["h_out", "h1", "new_h", "output_1"], into: &h)
          try predict.read(["c_out", "c1", "new_c", "output_2"], into: &c)
        }, joint: { frame in
          let first = frame * TDT.rowWidth
          try joint.write(["enc_frame", "args_0"], window.values[first..<(first + TDT.rowWidth)])
          try joint.write(["dec_out", "args_1"], decOut[...])
          try joint.run()
          try joint.read(["logits", "output_0"], into: &logits)
          let choice = TDT.choice(logits)
          guard !logits[choice.token].isNaN else {
            throw AudioError.message("The speech model returned NaN for a part of the recording.")
          }
          return choice
        })
        let segment = tokenizer.segment(emissions, at: window.position)
        return window.position.isLast ? segment : segment.droppingGuess(window.loudness)
      }
    }).waiting(for: graphs.turn)
  }
}
