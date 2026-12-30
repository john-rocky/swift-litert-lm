import Foundation

// Trim in the source timebase before resampling so earlier buffers cannot shift the seam.
func resumeOffset(start: Double, timestamp: Double, rate: Double, count: Int) -> Int {
  let frames = ((start - timestamp) * rate - 1e-6).rounded(.up)
  return Int(min(Double(count), max(0, frames)))
}

#if canImport(AVFoundation)
import AVFoundation

final class AudioFileReader {
  private let reader: AVAssetReader
  private let track: AVAssetReaderTrackOutput
  private var sample: CMSampleBuffer?
  private var sampleOffset = 0
  private var converter: AVAudioConverter?
  private var done = false
  private(set) var origin: TimeInterval = 0

  init(url: URL, from start: TimeInterval = 0) async throws {
    // Without precise timing, a start in the middle of a variable bit rate MP3 can land a second away.
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    guard let audio = try await asset.loadTracks(withMediaType: .audio).first else {
      throw AudioError.message("The file has no audio track")
    }
    reader = try AVAssetReader(asset: asset)
    track = AVAssetReaderTrackOutput(track: audio, outputSettings: [
      AVFormatIDKey: kAudioFormatLinearPCM,
      AVLinearPCMBitDepthKey: 32,
      AVLinearPCMIsFloatKey: true,
      AVLinearPCMIsBigEndianKey: false,
      AVLinearPCMIsNonInterleaved: false,
    ])
    track.alwaysCopiesSampleData = false
    guard reader.canAdd(track) else { throw AudioError.message("Cannot read the audio track") }
    reader.add(track)
    if start > 0 {
      let range = try await audio.load(.timeRange)
      if !start.isFinite || start >= range.end.seconds { return }
      // Leave room for an imprecise seek to land before the wanted sample.
      let time = CMTime(seconds: max(0, start - 1), preferredTimescale: 1_000_000_000)
      reader.timeRange = CMTimeRange(start: time, duration: .positiveInfinity)
      origin = start
    }
    guard reader.startReading() else { throw reader.error ?? AudioError.message("Cannot start reading audio") }
    while let sample = try nextSample() {
      guard let description = CMSampleBufferGetFormatDescription(sample) else {
        throw AudioError.message("Missing audio format")
      }
      let format = AVAudioFormat(cmAudioFormatDescription: description)
      let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds
      guard time.isFinite else { throw AudioError.message("Missing audio timestamp") }
      let count = CMSampleBufferGetNumSamples(sample)
      sampleOffset = resumeOffset(start: origin, timestamp: time, rate: format.sampleRate, count: count)
      if sampleOffset == count { continue }
      self.sample = sample
      origin = max(origin, time + Double(sampleOffset) / format.sampleRate)
      guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                       sampleRate: Double(WindowReader.sampleRate), channels: 1, interleaved: false),
            let converter = AVAudioConverter(from: format, to: target)
      else { throw AudioError.message("Cannot convert the audio format to mono PCM") }
      converter.downmix = true
      self.converter = converter
      break
    }
  }

  deinit { if reader.status == .reading { reader.cancelReading() } }

  private func nextSample() throws -> CMSampleBuffer? {
    try Task.checkCancellation()
    while let sample = track.copyNextSampleBuffer() {
      if CMSampleBufferGetNumSamples(sample) > 0 { return sample }
      try Task.checkCancellation()
    }
    if reader.status == .completed { return nil }
    throw reader.error ?? AudioError.message("Audio reader stopped before reaching the end")
  }

  private func input(_ requested: AVAudioPacketCount, format: AVAudioFormat) throws -> AVAudioPCMBuffer? {
    if sample == nil {
      sample = try nextSample()
      sampleOffset = 0
    }
    guard let sample else { return nil }
    let count = min(max(Int(requested), 1), 8192, CMSampleBufferGetNumSamples(sample) - sampleOffset)
    guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))
    else { throw AudioError.message("Cannot allocate a PCM input buffer") }
    buffer.frameLength = AVAudioFrameCount(count)
    let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
      sample, at: Int32(sampleOffset), frameCount: Int32(count), into: buffer.mutableAudioBufferList
    )
    guard status == 0 else { throw AudioError.message("Cannot read PCM samples (\(status))") }
    sampleOffset += count
    if sampleOffset == CMSampleBufferGetNumSamples(sample) { self.sample = nil }
    return buffer
  }

  func read() throws -> [Float]? {
    guard !done, let converter else { return nil }
    guard let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: 4096)
    else { throw AudioError.message("Cannot allocate a PCM output buffer") }
    let format = converter.inputFormat   // Asking the converter for it inside the input block ends the app on iOS 27.
    while !done {
      try Task.checkCancellation()
      var readError: Error?
      var convertError: NSError?
      output.frameLength = 0
      let status = converter.convert(to: output, error: &convertError) { requested, state in
        do {
          let buffer = try self.input(requested, format: format)
          state.pointee = buffer == nil ? .endOfStream : .haveData
          return buffer
        } catch {
          readError = error
          state.pointee = .endOfStream
          return nil
        }
      }
      if let readError { throw readError }
      if status == .error { throw convertError ?? AudioError.message("PCM conversion failed") }
      done = status == .endOfStream
      if output.frameLength > 0, let samples = output.floatChannelData?[0] {
        return Array(UnsafeBufferPointer(start: samples, count: Int(output.frameLength)))
      }
    }
    return nil
  }
}
#endif
