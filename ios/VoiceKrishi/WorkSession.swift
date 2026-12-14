import AVFoundation
import SwiftUI

@MainActor
final class WorkSession: ObservableObject {
    @Published var address = "192.168.4.1" {
        didSet { led = nil; manualAvailable = false }
    }
    @Published private(set) var manualAvailable = false
    @Published private(set) var led: String?
    @Published private(set) var listening = false
    @Published private(set) var busy = false
    @Published private(set) var input = ""
    @Published private(set) var status = "Join VoiceKrishi-Node in Wi-Fi Settings, then check the connection."

    private let audio = HeadsetAudio()
    private var detector: WakeDetector?
    private var samples: [Int16] = []
    private var phrase: [Int16] = []
    private var preRoll: [Int16] = []
    private var quietBlocks = 0
    private var voicedBlocks = 0
    private var deadline: Date?
    private var mutedUntil = Date.distantPast
    private var tone: AVAudioPlayer?
    private var generation = 0

    func refresh() async {
        guard !busy else { return }
        busy = true
        defer { busy = false }
        do {
            let state = try await BoardClient(address: address).request("/v1/health")
            led = state.led
            manualAvailable = state.manual == true
            status = "Controller connected."
        } catch { unavailable(error) }
    }

    func setOutput(_ enabled: Bool) async {
        guard !busy, led != nil, manualAvailable else { return }
        busy = true
        clearPhrase()
        deadline = nil
        defer { busy = false }
        do {
            let state = try await BoardClient(address: address)
                .request(enabled ? "/v1/led/on" : "/v1/led/off", manual: true)
            led = state.led
            status = "Controller confirmed \(state.led)."
        } catch { unavailable(error) }
    }

    func start() async {
        guard !busy, !listening else { return }
        busy = true
        defer { busy = false }
        do {
            let state = try await BoardClient(address: address).request("/v1/health")
            led = state.led
            manualAvailable = state.manual == true
            detector = try WakeDetector()
            try await audio.start { [weak self] frames in
                DispatchQueue.main.async { self?.consume(frames) }
            }
            guard let name = audio.inputName else {
                throw VoiceKrishiError.unavailable("Bluetooth microphone unavailable.")
            }
            input = name
            listening = true
            waitForWake()
        } catch {
            stop()
            unavailable(error)
        }
    }

    func stop(message: String = "Listening stopped.") {
        generation += 1
        listening = false
        audio.stop()
        input = ""
        deadline = nil
        clearPhrase()
        status = message
    }

    func routeChanged() {
        if listening, audio.inputName != input {
            stop(message: "Headset input changed. Reconnect it and start listening again.")
        }
    }

    private func unavailable(_ error: Error) {
        led = nil
        status = "Controller state unconfirmed. \(error.localizedDescription)"
    }

    private func waitForWake() {
        deadline = nil
        clearPhrase()
        status = "Listening for “VoiceKrishi”."
    }

    private func clearPhrase() {
        samples.removeAll(keepingCapacity: true)
        phrase.removeAll(keepingCapacity: true)
        preRoll.removeAll(keepingCapacity: true)
        quietBlocks = 0
        voicedBlocks = 0
    }

    private func consume(_ frames: [Int16]) {
        guard listening, !busy, Date() >= mutedUntil else { return }
        if audio.inputName != input {
            routeChanged()
            return
        }
        if let deadline, Date() >= deadline { waitForWake() }
        samples.append(contentsOf: frames)
        while samples.count >= 1600 {
            let block = Array(samples.prefix(1600))
            samples.removeFirst(1600)
            if let complete = segment(block) {
                // Handle one segment at a time. A wake cue clears buffered audio.
                recognize(complete)
                return
            }
        }
    }

    private func segment(_ block: [Int16]) -> [Int16]? {
        let energy = block.reduce(0.0) { $0 + Double($1) * Double($1) }
        let voiced = energy >= 380.0 * 380.0 * Double(block.count)
        if phrase.isEmpty {
            if !voiced {
                preRoll.append(contentsOf: block)
                if preRoll.count > 3200 { preRoll.removeFirst(1600) }
                return nil
            }
            phrase = preRoll
        }
        if phrase.count < 49_600 { phrase.append(contentsOf: block) }
        if voiced { voicedBlocks += 1 }
        quietBlocks = voiced ? 0 : quietBlocks + 1
        guard quietBlocks >= 3 else { return nil }
        let result = voicedBlocks >= 2 && phrase.count < 49_600 ? Array(phrase.dropLast(3200)) : nil
        clearPhrase()
        return result
    }

    private func recognize(_ phrase: [Int16]) {
        if deadline == nil {
            do {
                guard let detector, try detector.score(phrase) >= 0.85 else { return }
                playTone(frequency: 880)
                mutedUntil = Date().addingTimeInterval(0.22)
                deadline = Date().addingTimeInterval(4.5)
                status = "Wake detected. Say one Kannada command."
            } catch {
                stop(message: error.localizedDescription)
            }
            return
        }
        deadline = nil
        busy = true
        let current = generation
        status = "Checking command on ESP32…"
        let window = WakeDetector.window(phrase, size: 32_000)
        let data = window.withUnsafeBytes { Data($0) }
        Task {
            defer { busy = false }
            do {
                let answer = try await BoardClient(address: address).request("/v1/infer", audio: data)
                guard current == generation else { return }
                led = answer.led
                clearPhrase()
                mutedUntil = Date().addingTimeInterval(0.22)
                switch answer.action {
                case "ON", "OFF":
                    playTone(frequency: answer.led == "ON" ? 1200 : 520)
                    status = "Controller confirmed \(answer.led). Listening for “VoiceKrishi”."
                default:
                    playTone(frequency: 260)
                    status = "No command confirmed. Say “VoiceKrishi” again."
                }
            } catch {
                guard current == generation else { return }
                clearPhrase()
                mutedUntil = Date().addingTimeInterval(0.22)
                playTone(frequency: 260)
                unavailable(error)
            }
        }
    }

    private func playTone(frequency: Double) {
        var data = Data("RIFF".utf8)
        func append<T: FixedWidthInteger>(_ value: T) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        let count = 2560
        append(UInt32(36 + 2 * count)); data.append(contentsOf: "WAVEfmt ".utf8)
        append(UInt32(16)); append(UInt16(1)); append(UInt16(1))
        append(UInt32(16_000)); append(UInt32(32_000)); append(UInt16(2)); append(UInt16(16))
        data.append(contentsOf: "data".utf8); append(UInt32(2 * count))
        for i in 0..<count {
            let envelope = min(1.0, Double(min(i, count - i)) / 160.0)
            append(Int16(4200 * envelope * sin(2 * .pi * frequency * Double(i) / 16_000)))
        }
        tone = try? AVAudioPlayer(data: data)
        tone?.play()
    }
}
