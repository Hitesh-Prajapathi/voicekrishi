#include "AudioFeatures.h"
#include "mel_features.h"

void wakeFeatures(const int16_t *pcm, float mean, float std, float scale, int zeroPoint, float *out) {
    voicekrishi::MelExtractor mel;
    int8_t quantized[49 * 40];
    mel.extractInt8(pcm, 19200, 384, 49, 40, mean, std, scale, zeroPoint, quantized);
    for (int i = 0; i < 49 * 40; ++i) {
        out[i] = (static_cast<int>(quantized[i]) - zeroPoint) * scale;
    }
}
