import AVFoundation
import SwiftUI

@main
struct VoiceKrishiApp: App {
    @StateObject private var session = WorkSession()

    var body: some Scene {
        WindowGroup {
            NavigationStack {
                Form {
                    Section("Work session") {
                        Label(session.status, systemImage: session.listening ? "waveform" : "waveform.slash")
                            .accessibilityElement(children: .combine)
                        if !session.input.isEmpty {
                            Label(session.input, systemImage: "headphones")
                        }
                        Button(session.listening ? "Stop listening" : "Start listening") {
                            if session.listening { session.stop() }
                            else { Task { await session.start() } }
                        }
                        .disabled(session.busy && !session.listening)
                    }
                    Section("Manual control") {
                        Toggle("Controller output", isOn: Binding(
                            get: { session.led == "ON" },
                            set: { enabled in Task { await session.setOutput(enabled) } }
                        ))
                        .disabled(!session.manualAvailable || session.led == nil || session.busy)
                        if session.led != nil && !session.manualAvailable {
                            Text("Update the ESP32 firmware to enable manual control.")
                                .foregroundStyle(.secondary)
                        }
                        Text(session.led.map { "Board reports \($0)" } ?? "State unconfirmed")
                            .foregroundStyle(.secondary)
                    }
                    Section("ESP32 connection") {
                        TextField("Controller IP address", text: $session.address)
                            .keyboardType(.decimalPad)
                            .disabled(session.listening || session.busy)
                        Button("Check connection") { Task { await session.refresh() } }
                            .disabled(session.busy)
                        Text("Join VoiceKrishi-Node in Wi-Fi Settings and allow local network access. The manual switch currently controls the bench LED.")
                            .foregroundStyle(.secondary)
                    }
                }
                .navigationTitle("VoiceKrishi")
                .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) { _ in
                    session.routeChanged()
                }
                .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { note in
                    if session.listening,
                       note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.began.rawValue {
                        session.stop(message: "Audio interrupted. Start listening again when ready.")
                    }
                }
            }
        }
    }
}
