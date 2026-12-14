// VoiceKrishi ESP32 command classifier node (USB Serial test + low-latency Wi-Fi AP HTTP).
// Bench-safe: drives only onboard LED (GPIO 2); external pump GPIOs remain unconfigured.
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "command_model_data.h"
#include "mel_features.h"

namespace {
constexpr int kLedPin = 2;
constexpr int kArenaSize = 44 * 1024;
constexpr size_t kPcmBytes = voicekrishi::kCmdSamples * sizeof(int16_t);  // 64000 bytes
constexpr float kConfThreshold = 0.55f;
constexpr float kMarginThreshold = 0.20f;
constexpr unsigned long kHttpTimeoutMs = 2000;
constexpr unsigned long kSerialTimeoutMs = 4000;

uint8_t* g_arena = nullptr;
int16_t* g_pcm = nullptr;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;
voicekrishi::MelExtractor g_mel;
WiFiServer g_server(80);
bool g_led_on = false;
}  // namespace

void setBenchOutput(bool enabled) {
  g_led_on = enabled;
  digitalWrite(kLedPin, enabled ? HIGH : LOW);
}

struct InferOutcome {
  int best_idx;
  float scores[voicekrishi::kNumClasses];
  const char* decision;  // "start", "stop", "other"
  const char* action;    // "ON", "OFF", "NONE"
  unsigned long feat_ms;
  unsigned long infer_ms;
  bool ok;
};

InferOutcome runInferenceOnPcm(const int16_t* pcm, int num_samples, bool debug_mel = false) {
  InferOutcome res{};
  unsigned long t0 = millis();
  g_mel.extractInt8(
      pcm, num_samples, voicekrishi::kCmdHop, voicekrishi::kNumFrames, voicekrishi::kNumMels,
      voicekrishi::kFeatureMean, voicekrishi::kFeatureStd,
      voicekrishi::kInputScale, voicekrishi::kInputZeroPoint, g_input->data.int8);
  unsigned long t1 = millis();
  res.feat_ms = t1 - t0;

  if (debug_mel) {
    Serial.print("MEL0=");
    for (int i = 0; i < 10; ++i) {
      Serial.print((int)g_input->data.int8[i]);
      Serial.print(i < 9 ? "," : "\n");
    }
  }

  if (g_interpreter->Invoke() != kTfLiteOk) {
    res.ok = false;
    res.decision = "error";
    res.action = "NONE";
    return res;
  }
  unsigned long t2 = millis();
  res.infer_ms = t2 - t1;
  res.ok = true;

  int best = 0;
  int second = 1;
  for (int i = 0; i < voicekrishi::kNumClasses; ++i) {
    int8_t q = g_output->data.int8[i];
    res.scores[i] = ((float)q - (float)voicekrishi::kOutputZeroPoint) * voicekrishi::kOutputScale;
    if (res.scores[i] > res.scores[best]) best = i;
  }
  second = (best == 0) ? 1 : 0;
  for (int i = 0; i < voicekrishi::kNumClasses; ++i) {
    if (i != best && res.scores[i] > res.scores[second]) second = i;
  }
  res.best_idx = best;

  // Apply confidence & margin rejection so uncertain speech maps safely to "other"
  float top_score = res.scores[best];
  float margin = top_score - res.scores[second];
  if (best < 2 && top_score >= kConfThreshold && margin >= kMarginThreshold) {
    res.decision = voicekrishi::kClassNames[best];
    if (best == 0) {
      setBenchOutput(true);
      res.action = "ON";
    } else {
      setBenchOutput(false);
      res.action = "OFF";
    }
  } else {
    res.decision = "other";
    res.action = "NONE";
  }
  return res;
}

bool readLineFromClient(WiFiClient& client, char* out, size_t cap, unsigned long start) {
  size_t used = 0;
  while (client.connected() && millis() - start < kHttpTimeoutMs) {
    int ch = client.read();
    if (ch < 0) { delay(1); continue; }
    if (ch == '\n') { out[used] = 0; return true; }
    if (ch == '\r') continue;
    if (used + 1 >= cap) return false;
    out[used++] = (char)ch;
  }
  return false;
}

void handleHttpClient(WiFiClient& client) {
  client.setNoDelay(true);
  unsigned long t_start = millis();
  char line[256];
  if (!readLineFromClient(client, line, sizeof(line), t_start)) return;

  if (!strcmp(line, "GET /v1/health HTTP/1.1") || !strcmp(line, "GET / HTTP/1.1")) {
    bool is_health = (strstr(line, "/v1/health") != nullptr);
    for (int n = 0; n < 32; ++n) {
      if (!readLineFromClient(client, line, sizeof(line), t_start)) return;
      if (!line[0]) break;
    }
    if (is_health) {
      char body[192];
      int blen = snprintf(body, sizeof(body),
          "{\"ok\":true,\"manual\":true,\"led\":\"%s\",\"heap\":%u,\"arena_used\":%u}",
          g_led_on ? "ON" : "OFF", ESP.getFreeHeap(),
          (unsigned)g_interpreter->arena_used_bytes());
      client.printf("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
                    blen, body);
    } else {
      const char* page =
          "<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
          "<title>VoiceKrishi Node</title><h1>VoiceKrishi ESP32</h1>"
          "<p>POST 64,000-byte 16kHz PCM16LE to <code>/v1/infer</code>.</p>";
      client.printf("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
                    (int)strlen(page), page);
    }
    return;
  }

  const bool manual_on = !strcmp(line, "POST /v1/led/on HTTP/1.1");
  const bool manual_off = !strcmp(line, "POST /v1/led/off HTTP/1.1");
  if (manual_on || manual_off) {
    bool from_app = false, empty_body = true, complete = false;
    for (int n = 0; n < 32; ++n) {
      if (!readLineFromClient(client, line, sizeof(line), t_start)) return;
      if (!line[0]) { complete = true; break; }
      if (!strcasecmp(line, "X-VoiceKrishi-Client: iPhone")) from_app = true;
      if (!strncasecmp(line, "Transfer-Encoding:", 18) ||
          (!strncasecmp(line, "Content-Length:", 15) && strcmp(line + 15, " 0"))) {
        empty_body = false;
      }
    }
    if (!from_app || !empty_body || !complete) {
      client.print("HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
      return;
    }
    setBenchOutput(manual_on);
    const char* body = manual_on ? "{\"led\":\"ON\"}" : "{\"led\":\"OFF\"}";
    client.printf("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %u\r\nConnection: close\r\n\r\n%s",
                  (unsigned)strlen(body), body);
    return;
  }

  bool is_infer = !strcmp(line, "POST /v1/infer HTTP/1.1");
  bool has_len = false, has_type = false, ended = false;
  for (int n = 0; is_infer && n < 32; ++n) {
    if (!readLineFromClient(client, line, sizeof(line), t_start)) { is_infer = false; break; }
    if (!line[0]) { ended = true; break; }
    if (!strncasecmp(line, "Content-Length:", 15)) {
      if (has_len || strcmp(line + 15, " 64000")) { is_infer = false; break; }
      has_len = true;
    }
    if (!strncasecmp(line, "Transfer-Encoding:", 18)) { is_infer = false; break; }
    if (!strcasecmp(line, "Content-Type: application/octet-stream")) {
      has_type = true;
    }
  }
  if (!(is_infer && ended && has_len && has_type)) {
    client.print("HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    return;
  }

  uint8_t* dst = reinterpret_cast<uint8_t*>(g_pcm);
  size_t received = 0;
  while (received < kPcmBytes && millis() - t_start < kHttpTimeoutMs) {
    int avail = client.available();
    if (avail > 0) {
      int to_read = (int)min((size_t)avail, kPcmBytes - received);
      int n = client.read(dst + received, to_read);
      if (n > 0) received += (size_t)n;
    } else if (!client.connected()) {
      break;
    } else {
      delay(1);
    }
  }
  if (received != kPcmBytes) {
    client.print("HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    return;
  }
  unsigned long t_rx = millis() - t_start;
  InferOutcome out = runInferenceOnPcm(g_pcm, voicekrishi::kCmdSamples, false);
  unsigned long t_total = millis() - t_start;

  char body[384];
  int blen = snprintf(body, sizeof(body),
      "{\"class\":\"%s\",\"action\":\"%s\",\"led\":\"%s\","
      "\"scores\":{\"start\":%.4f,\"stop\":%.4f,\"other\":%.4f},"
      "\"rx_ms\":%lu,\"feat_ms\":%lu,\"infer_ms\":%lu,\"total_ms\":%lu,\"heap\":%u}",
      out.decision, out.action, g_led_on ? "ON" : "OFF",
      out.scores[0], out.scores[1], out.scores[2],
      t_rx, out.feat_ms, out.infer_ms, t_total, ESP.getFreeHeap());
  client.printf("HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
                out.ok ? "200 OK" : "500 Internal Server Error", blen, body);
  Serial.printf("WIFI class=%s action=%s scores=%.3f,%.3f,%.3f rx_ms=%lu feat_ms=%lu infer_ms=%lu total_ms=%lu\n",
                out.decision, out.action, out.scores[0], out.scores[1], out.scores[2],
                t_rx, out.feat_ms, out.infer_ms, t_total);
}

void handleSerialCommand() {
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  if (!cmd.length()) return;

  if (cmd == "PING") {
    if (!g_interpreter) {
      Serial.println("ERR not_initialized");
      return;
    }
    Serial.printf("PONG heap=%u max_alloc=%u arena_used=%u model_bytes=%u led=%s\n",
                  ESP.getFreeHeap(), ESP.getMaxAllocHeap(),
                  (unsigned)g_interpreter->arena_used_bytes(),
                  voicekrishi::g_command_model_len, g_led_on ? "ON" : "OFF");
    return;
  }

  bool is_pcm = cmd.startsWith("PCM ");
  bool is_dbg = cmd.startsWith("PCM_DBG ");
  if (is_pcm || is_dbg) {
    size_t nbytes = (size_t)cmd.substring(is_dbg ? 8 : 4).toInt();
    if (nbytes == 0 || nbytes > kPcmBytes || (nbytes % 2 != 0)) {
      Serial.println("ERR bad_length");
      return;
    }
    Serial.println("READY_RX");
    Serial.flush();
    uint8_t* dst = reinterpret_cast<uint8_t*>(g_pcm);
    size_t got = 0;
    unsigned long t0 = millis();
    while (got < nbytes && millis() - t0 < kSerialTimeoutMs) {
      int avail = Serial.available();
      if (avail > 0) {
        int r = Serial.readBytes(dst + got, min((size_t)avail, nbytes - got));
        if (r > 0) got += (size_t)r;
      } else {
        delay(1);
      }
    }
    if (got != nbytes) {
      Serial.printf("ERR timeout got=%u expected=%u\n", (unsigned)got, (unsigned)nbytes);
      return;
    }
    if (nbytes < kPcmBytes) {
      memset(dst + nbytes, 0, kPcmBytes - nbytes);
    }
    unsigned long rx_ms = millis() - t0;
    InferOutcome out = runInferenceOnPcm(g_pcm, voicekrishi::kCmdSamples, is_dbg);
    Serial.printf("RESULT class=%s action=%s led=%s scores=%.4f,%.4f,%.4f rx_ms=%lu feat_ms=%lu infer_ms=%lu\n",
                  out.decision, out.action, g_led_on ? "ON" : "OFF",
                  out.scores[0], out.scores[1], out.scores[2],
                  rx_ms, out.feat_ms, out.infer_ms);
    return;
  }

  Serial.println("ERR unknown_cmd");
}

void setup() {
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, LOW);
  Serial.setRxBufferSize(8192);
  Serial.begin(460800);
  Serial.setTimeout(50);
  delay(200);

  // Allocate large contiguous audio + arena buffers before Wi-Fi fragments heap.
  g_pcm = (int16_t*)malloc(kPcmBytes);
  g_arena = (uint8_t*)heap_caps_aligned_alloc(16, kArenaSize, MALLOC_CAP_8BIT);
  if (!g_arena || !g_pcm) {
    Serial.printf("ERR malloc_failed pcm=%p arena=%p max_alloc=%u\n",
                  g_pcm, g_arena, ESP.getMaxAllocHeap());
    return;
  }

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);  // Disable Wi-Fi modem sleep for minimum HTTP latency
  bool ap_ok = WiFi.softAP("VoiceKrishi-Node", "voicekrishi2026");
  g_server.begin();

  const tflite::Model* model = tflite::GetModel(voicekrishi::g_command_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERR schema_mismatch");
    return;
  }

  static tflite::MicroMutableOpResolver<9> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddMaxPool2D();
  resolver.AddShape();
  resolver.AddStridedSlice();
  resolver.AddPack();
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interp(model, resolver, g_arena, kArenaSize);
  if (static_interp.AllocateTensors() != kTfLiteOk) {
    Serial.println("ERR allocate_tensors_failed");
    return;
  }
  g_interpreter = &static_interp;
  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);

  Serial.printf("VK_READY ap=%d ip=%s arena_used=%u heap=%u model=%u\n",
                ap_ok ? 1 : 0, WiFi.softAPIP().toString().c_str(),
                (unsigned)g_interpreter->arena_used_bytes(),
                ESP.getFreeHeap(), voicekrishi::g_command_model_len);
}

void loop() {
  if (Serial.available()) {
    handleSerialCommand();
  }
  if (!g_interpreter) {
    delay(10);
    return;
  }
  WiFiClient client = g_server.accept();
  if (client) {
    handleHttpClient(client);
    client.stop();
  } else {
    delay(1);
  }
}
