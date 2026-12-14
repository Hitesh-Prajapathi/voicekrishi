#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void wakeFeatures(const int16_t *pcm, float mean, float std, float scale, int zeroPoint, float *out);
#ifdef __cplusplus
}
#endif
