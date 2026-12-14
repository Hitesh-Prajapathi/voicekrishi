# VoiceKrishi · Three-minute video script

Hitesh Kumar · 2548525 · TinyThink Sprint · MAI524B-5

Read the quoted lines. Text in italics is a filming cue. Leave the live wake and acknowledgement tones audible. Rehearse once and trim pauses to finish at 3:00.

## 0:00–0:25 · Problem

*Show the title, your name, the phone, earphones and ESP32.*

> “Hi, I’m Hitesh Kumar, and this is VoiceKrishi.”
>
> “The problem is simple. When a person’s hands are occupied, reaching for a screen or a switch interrupts their work.”
>
> “VoiceKrishi lets a Kannada speaker issue a hands-free command without internet access. The application is motivated by agricultural accessibility under SDG Two. This bench demo controls an LED.”

## 0:25–0:55 · Workflow

*Show the workflow diagram and point to the two devices.*

> “The Bluetooth earphones provide the microphone. The iPhone listens locally for the wake word, VoiceKrishi.”
>
> “After the ready tone, the phone captures one phrase and sends a two-second audio window over local Wi-Fi.”
>
> “The ESP32 extracts log-mel features and runs a small convolutional model. It decides START, STOP, or other, then sends the LED state back to the phone.”
>
> “I collected Kannada examples from volunteers and used public speech as additional negative examples.”

## 0:55–1:37 · Benchmark and limitations

*Show the paired table, then the confusion matrix.*

> “I compared float thirty-two and full int eight on the same three speaker-group folds.”
>
> “The float model classified sixty-two of eighty-eight clips correctly. Int eight classified sixty-one. Quantization cut the model from fifteen point four to twelve point three kilobytes, so I deployed int eight.”
>
> “On the ESP32, feature extraction took a median of forty-five milliseconds and inference took seventy-six milliseconds.”
>
> “The confusion matrix shows why accuracy alone is insufficient. The model missed some STOP phrases and sometimes labeled other speech as START. The app uses a wake gate, and the firmware rejects low-confidence decisions.”

## 1:37–2:40 · Live demonstration

*Use one shot with the iPhone display and ESP32 LED visible. Begin with the board OFF. Join the board’s Wi-Fi and have VoiceKrishi open before recording.*

> “The iPhone is connected directly to the ESP32’s Wi-Fi. The app reports that the controller is off.”
>
> “I tap Start listening. The phone shows the headset microphone.”
>
> “VoiceKrishi.”

*Wait for the ready tone.*

> “Neeranna bidu.”

*Wait for the board response and show the LED ON.*

> “The ESP32 recognized START. The LED is on, and the app received confirmation.”
>
> “VoiceKrishi.”

*Wait for the ready tone.*

> “Neerannu nillisu.”

*Wait for confirmation and show the LED OFF.*

> “The ESP32 recognized STOP. I can also use the manual switch in the app.”

*Tap manual ON, then OFF. Hold on the confirmed OFF state.*

## 2:40–3:00 · Conclusion and credits

*Show the deployed artifacts and brief source credits.*

> “VoiceKrishi combines offline wake detection on the phone with keyword classification on a real ESP32.”
>
> “The completed demo shows both voice and manual LED control. My next step is to test first-attempt STOP and false START rates with more unseen speakers and different headset conditions.”
>
> “Thank you.”

*Credits on screen: Kannada volunteer recordings · OpenSLR SLR79 · TensorFlow Mini Speech Commands · Arduino-ESP32 · TensorFlow Lite Micro · Apple Core ML.*
