# VoiceKrishi

VoiceKrishi is an offline Kannada keyword-spotting system for hands-free operation when a user cannot conveniently touch a screen. A Bluetooth headset and iPhone detect the wake word. An ESP-WROOM-32 classifies the following Kannada phrase and switches a bench LED. The agricultural accessibility motivation links the project to **SDG 2 — Zero Hunger**. The demonstrated system measures speech recognition and LED actuation.

**Hitesh Kumar · 2548525 · TinyThink Sprint · MAI524B-5 Tiny ML**

## Approach and workflow

```mermaid
flowchart TD
  A["Volunteer recordings via browser collector"] --> B["Consent check, labels, speaker and session IDs"]
  P["OpenSLR Kannada and Speech Commands negatives"] --> C["16 kHz mono PCM preparation"]
  B --> C
  C --> D["Speaker-group split for evaluation"]
  D --> E["Training-only waveform and spectrogram augmentation"]
  D --> V["Held-out original volunteer clips"]
  E --> F["49 × 40 log-mel features and training-fold normalization"]
  F --> G["Train compact depthwise CNNs"]
  G --> H["Export float32 and representative-calibrated int8 TFLite"]
  H --> V
  H --> I["Embed command int8 model and feature parameters in ESP32 firmware"]
  H --> J["Convert wake float network to Core ML and bundle in iPhone app"]
  K["Bluetooth headset microphone"] --> L["iPhone wake detection"]
  J --> L
  L --> M["Ready tone, phrase endpoint, 2-second PCM window"]
  M --> N["Local HTTP POST over ESP32 Wi-Fi AP"]
  N --> O["ESP32 log-mel features, int8 inference and confidence gate"]
  I --> O
  O --> Q["START / STOP / other decision and LED state"]
  Q --> R["JSON acknowledgement and iPhone feedback"]
  S["iPhone manual switch"] --> T["Explicit LED on/off endpoint"]
  T --> Q
```

The iPhone listens during a user-started work session. After **VoiceKrishi**, it gives a ready tone and accepts one utterance. **ನೀರನ್ನ ಬಿಡು** (*Neeranna bidu*) means START, **ನೀರನ್ನು ನಿಲ್ಲಿಸು** (*Neerannu nillisu*) means STOP, and other speech may be rejected. The app sends one 64,000-byte PCM body to `POST /v1/infer`. The ESP32 returns its decision and LED state. The manual switch uses `POST /v1/led/on` and `POST /v1/led/off`. The phone and board communicate locally without internet.

## Repository components

| Component | Location |
|---|---|
| Browser recording interface | [collector/dist](collector/dist) |
| Volunteer import, preprocessing, training, augmentation, and benchmark tooling | [scripts](scripts) |
| SwiftUI app, Bluetooth audio, wake detector, and HTTP client | [ios](ios) |
| Arduino ESP32 firmware, TFLite Micro model, and feature extractor | [firmware/voicekrishi_node](firmware/voicekrishi_node) |
| Model artifacts and normalization / quantization metadata | [models](models) |
| Measured benchmark output and evaluation notes | [submission](submission) |

## Run and reproduce

1. Build [the iPhone project](ios/VoiceKrishi.xcodeproj) using Xcode. Pair the Bluetooth headset and allow microphone and local-network permissions. See [iPhone setup](ios/README.md).
2. Compile and upload `firmware/voicekrishi_node` for `esp32:esp32:esp32` with Arduino-ESP32 3.3.12 and Chirale_TensorFLowLite 2.0.0. The bench firmware drives GPIO 2.
3. Join the board’s **VoiceKrishi-Node** Wi-Fi, open the iPhone app, tap **Check connection**, then **Start listening**. Pairing details are in the firmware. Show both voice and manual LED operation.
4. To reproduce the ML pipeline, use Python 3.12 and install `requirements-audio.txt` and the training packages in `requirements-training.txt`. The separate course dataset archive contains the prepared volunteer WAVs and their manifest. Restore the original speaker/session folders into `data/prepared/volunteers` using the dataset guide. The public negatives can be fetched separately.

```sh
python scripts/fetch_public.py
python scripts/prepare_audio.py --public
python scripts/benchmark_command.py --epochs 32 --out submission/benchmark.json
python scripts/check_kws_parity.py
# To retrain and replace model exports, run the following separately.
python scripts/train_kws.py
python scripts/export_wake_coreml.py
```

## Models to submit

- **ESP32 deployable** · [command_int8.tflite](models/command_int8.tflite)
- **iPhone deployable** · [Wake.mlmodel](ios/VoiceKrishi/Wake.mlmodel) and its [WakeConfig.json](ios/VoiceKrishi/WakeConfig.json)
- **Comparison and repro artifacts** · [command_float.tflite](models/command_float.tflite), [wake_float.tflite](models/wake_float.tflite), [wake_int8.tflite](models/wake_int8.tflite), [model_config.json](models/model_config.json). The wake TFLite exports are research artifacts. Core ML is used on the iPhone.

## Evaluation and acknowledgements

The bench measured **45 ms** median ESP32 feature extraction, **76 ms** inference, and a **42,172-byte** tensor arena. In 118 USB replay trials, board and host decisions agreed in every case. The volunteer replay clips were available to training. Two unrelated clips triggered START during that replay. Speaker-group evaluation results and the matched float32/int8 comparison are documented in [Evidence](submission/EVIDENCE.md).

Volunteers supplied the original Kannada phrases. Public negatives came from [OpenSLR SLR79](https://openslr.org/79/) (Google, He et al., CC BY-SA 4.0) and the [TensorFlow Mini Speech Commands example](https://www.tensorflow.org/tutorials/audio/simple_audio) (Pete Warden’s Speech Commands, CC BY 4.0). Runtime components include TensorFlow Lite Micro via [Chirale_TensorFlowLite](https://github.com/spaziochirale/Chirale_TensorFlowLite), Arduino-ESP32 and Apple Core ML. The volunteer dataset is supplied through the restricted submission channel. The repository contains no volunteer recordings.
