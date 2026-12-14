# VoiceKrishi on iPhone

This is the native bench app for iPhone running iOS 17 or later. The iPhone handles the Bluetooth headset microphone and the bundled Core ML wake word. When armed, it sends one two-second, mono 16 kHz PCM16LE window to the ESP32. The ESP32 retains the Kannada command model, returns the bench LED state, and the app plays feedback through the headset.

## Run on your iPhone

1. Connect and unlock the iPhone, trust the Mac if prompted, and select the phone in Xcode. Open [VoiceKrishi.xcodeproj](VoiceKrishi.xcodeproj). In Signing & Capabilities select your Apple ID team, then Run. Follow Xcode's Developer Mode prompt if it appears.
2. Pair the earphones in iPhone Bluetooth Settings. Join the ESP32's VoiceKrishi-Node access point in Wi-Fi Settings. The current bench sketch supplies the network and password. Its default controller address is 192.168.4.1.
3. Open VoiceKrishi. Allow Local Network and Microphone access. Tap **Check connection**, then **Start listening**. Confirm the app displays the Bluetooth headset as its input.
4. Say **VoiceKrishi**, wait for the short high tone, then say one command. The app waits for the ESP32 response. The higher confirmation tone means the board reports ON, the lower confirmation tone means OFF, and the low error tone means the command was rejected or its result was unconfirmed. Tap **Stop listening** when the work session ends.
5. The manual switch sends an explicit LED ON or OFF and displays the returned state. The updated `firmware/voicekrishi_node` must be flashed to enable it. The existing firmware can still serve the health and voice inference routes.

The app declares background audio for a user-started session. Verify it on the intended iPhone and headset by first testing with the screen on, then locking it and listening for the wake and confirmation cues. Check headset removal and phone-call interruption. Keep the pump disconnected during this bench test.

The prototype uses Wi-Fi Settings for joining the controller, then checks the local address in the app. It uses a bench-only HTTP connection on the ESP32 access point. The manual request header identifies the app protocol and does not authenticate a user.

## Build and model packaging

Build without device signing from the project root:

```sh
xcodebuild -project ios/VoiceKrishi.xcodeproj -target VoiceKrishi -sdk iphoneos CODE_SIGNING_ALLOWED=NO build
```

Re-export the bundled Core ML model after retraining the wake detector. The Python environment needs TensorFlow, Core ML Tools, NumPy and the existing audio dependencies. Conversion compares TensorFlow Lite and Core ML scores on the current set of volunteer clips before saving resources.

```sh
.venv/bin/python scripts/export_wake_coreml.py
```
