import AVFoundation
import Foundation

/// The tap converts headset-rate audio to the same 16 kHz PCM used for training.
final class HeadsetAudio {
    private let engine = AVAudioEngine()
    private let session = AVAudioSession.sharedInstance()
    private var isInstalled = false

    var inputName: String? {
        session.currentRoute.inputs.first(where: { $0.portType == .bluetoothHFP })?.portName
    }

    func start(onSamples: @escaping ([Int16]) -> Void) async throws {
        guard await AVAudioApplication.requestRecordPermission() else {
            throw VoiceKrishiError.unavailable("Allow microphone access in Settings.")
        }
        do {
            try session.setCategory(.playAndRecord, mode: .voiceChat, options: .allowBluetoothHFP)
            try session.setActive(true)
            guard let input = session.availableInputs?.first(where: { $0.portType == .bluetoothHFP }) else {
                throw VoiceKrishiError.unavailable("Pair a Bluetooth headset with a microphone in Settings.")
            }
            try session.setPreferredInput(input)
            for _ in 0..<15 where inputName == nil {
                try await Task.sleep(for: .milliseconds(100))
            }
            guard inputName != nil else {
                throw VoiceKrishiError.unavailable("The headset microphone did not become active.")
            }
            let node = engine.inputNode
            let source = node.outputFormat(forBus: 0)
            guard source.sampleRate > 0, source.channelCount > 0,
                  let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                             channels: 1, interleaved: false),
                  let converter = AVAudioConverter(from: source, to: target) else {
                throw VoiceKrishiError.unavailable("Could not open the headset audio format.")
            }
            node.installTap(onBus: 0, bufferSize: 1024, format: source) { buffer, _ in
                let capacity = AVAudioFrameCount(ceil(Double(buffer.frameLength) * target.sampleRate / source.sampleRate)) + 32
                guard let converted = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }
                var pulled = false
                let status = converter.convert(to: converted, error: nil) { _, flag in
                    flag.pointee = pulled ? .noDataNow : .haveData
                    if pulled { return nil }
                    pulled = true
                    return buffer
                }
                guard status != .error, let samples = converted.int16ChannelData?[0],
                      converted.frameLength > 0 else { return }
                onSamples(Array(UnsafeBufferPointer(start: samples, count: Int(converted.frameLength))))
            }
            isInstalled = true
            engine.prepare()
            try engine.start()
        } catch {
            stop()
            throw error
        }
    }

    func stop() {
        engine.stop()
        if isInstalled {
            engine.inputNode.removeTap(onBus: 0)
            isInstalled = false
        }
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }
}
