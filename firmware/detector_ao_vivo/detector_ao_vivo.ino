// Detector de queda ao vivo: MPU6050 -> gatilho de 2 g -> janela de 3 s -> CNN int8 (TFLM) -> buzzer.
// Repete o pré-processamento do treino (detector_queda.py):
//   - SisFall a 200 Hz com média de 4 amostras -> 50 Hz; aqui: MPU6050 a 200 Hz, média de 4 -> 50 Hz
//   - ±16 g, dados em g
//   - gatilho: |a| > 2 g -> pico nas próximas 25 amostras -> janela [pico-50, pico+100) -> ignora 50 amostras
//   - orientação: em pé, eixo Y aponta para a gravidade (≈ -1 g). Na partida, com o sensor parado na posição
//     "em pé", mede-se a gravidade e calcula-se a rotação que a leva para (0, -1, 0).
// Ligações: SDA D21, SCL D22, buzzer D23 (buzzer + no D23, - no GND).
//
// Serial (115200), lida pelo firmware/visualizador.py ou pelo Monitor Serial da IDE:
//   recebe  'c'                      -> recalibra a orientação (segurar a placa em pé, parada)
//   envia   D,n,ax,ay,az             -> cada amostra a 50 Hz, já rotacionada, em g (n = índice da amostra)
//   envia   [evento k] pico P g -> QUEDA|atividade normal (p_queda = ..., logits [..], t ms) n=<amostra do pico>
//   envia   (ativo) ...              -> resumo a cada 3 s;  CALIBRADO -> fim da calibração
// Na queda, o buzzer dá 6 bips sem travar a leitura do sensor.

#include <Wire.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

const int PINO_BUZZER = 23;
const uint8_t MPU = 0x68;
const float LSB_POR_G = 2048.0f;  // ±16 g
const uint32_t PERIODO_US = 5000; // 200 Hz
const int MEDIA = 4;              // 200 Hz -> 50 Hz
const int POST_SAMPLES = WINDOW - PRE_SAMPLES;

constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// buffer circular das amostras a 50 Hz (já rotacionadas, em g)
const int RB = 512;  // potência de 2, > WINDOW + folga
float buf[RB][3];
float mag[RB];
long n = -1;          // índice absoluto da última amostra gravada
long scan = 0;        // próxima amostra a examinar pelo gatilho
long pendente = -1;   // pico de um evento esperando completar a janela
int eventos = 0, quedas = 0;
float pico_status = 0;  // maior |a| desde o último status (para ver o quanto cada movimento chega)

float R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

// ---------- MPU6050 ----------
void escreve(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU); Wire.write(reg); Wire.write(val); Wire.endTransmission();
}
bool le_acc(float g[3]) {
  Wire.beginTransmission(MPU); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU, (uint8_t)6) != 6) return false;
  for (int k = 0; k < 3; k++) {
    int16_t v = (Wire.read() << 8) | Wire.read();
    g[k] = v / LSB_POR_G;
  }
  return true;
}

// ---------- buzzer ----------
void bip(int ms) { tone(PINO_BUZZER, 2000, ms); delay(ms); noTone(PINO_BUZZER); }
// alarme não bloqueante: 6 bips de 250 ms a cada 400 ms, tocados pelo loop (o gráfico não congela)
int bips_restantes = 0;
uint32_t proximo_bip = 0;
void alarme() { bips_restantes = 6; proximo_bip = millis(); }
void toca_alarme() {
  if (bips_restantes > 0 && (int32_t)(millis() - proximo_bip) >= 0) {
    tone(PINO_BUZZER, 2000, 250);
    bips_restantes--;
    proximo_bip += 400;
  }
}

// ---------- calibração da orientação ----------
void calibra() {
  Serial.println("Calibrando: segure o sensor PARADO na posicao 'em pe' (como vai ficar na cintura)...");
  bip(100); delay(1500);
  float s[3] = {0, 0, 0}; int cnt = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < 2000) {
    float g[3];
    if (le_acc(g)) { for (int k = 0; k < 3; k++) s[k] += g[k]; cnt++; }
    delay(5);
  }
  float u[3], norma = 0;
  for (int k = 0; k < 3; k++) { u[k] = s[k] / cnt; norma += u[k] * u[k]; }
  norma = sqrtf(norma);
  Serial.printf("Gravidade medida (sensor): [%.2f, %.2f, %.2f] g, |g| = %.2f\n", u[0], u[1], u[2], norma);
  for (int k = 0; k < 3; k++) u[k] /= norma;
  // rotação mínima (Rodrigues) que leva u para t = (0, -1, 0)
  const float t[3] = {0, -1, 0};
  float v[3] = {u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]};
  float c = u[0] * t[0] + u[1] * t[1] + u[2] * t[2];
  float s2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (c < -0.9999f) {  // u ≈ (0, 1, 0): gira 180° em torno de X
    float Rf[3][3] = {{1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
    memcpy(R, Rf, sizeof(R));
  } else {
    float K[3][3] = {{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
    float f = (s2 > 1e-9f) ? (1 - c) / s2 : 0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        float K2 = 0;
        for (int m = 0; m < 3; m++) K2 += K[i][m] * K[m][j];
        R[i][j] = (i == j ? 1 : 0) + K[i][j] + K2 * f;
      }
  }
  float r[3];
  for (int i = 0; i < 3; i++) r[i] = R[i][0] * u[0] * norma + R[i][1] * u[1] * norma + R[i][2] * u[2] * norma;
  Serial.printf("Depois da rotacao (modelo): [%.2f, %.2f, %.2f] g  (esperado ~[0, -1, 0])\n", r[0], r[1], r[2]);
  bip(100); delay(100); bip(100);
  Serial.println("Pronto. Detector ativo.\n");
  Serial.println("CALIBRADO");
}

// ---------- CNN ----------
void classifica(long pico) {
  int8_t* in = input->data.int8;
  long ini = pico - PRE_SAMPLES;
  for (int i = 0; i < WINDOW; i++) {
    int idx = (ini + i) & (RB - 1);
    for (int k = 0; k < N_CH; k++) {
      int q = (int)lroundf(buf[idx][k] / INPUT_SCALE) + INPUT_ZERO_POINT;
      in[i * N_CH + k] = (int8_t)constrain(q, -128, 127);
    }
  }
  uint32_t t0 = micros();
  interpreter->Invoke();
  uint32_t dt = micros() - t0;
  int8_t l0 = output->data.int8[0], l1 = output->data.int8[1];
  float s = output->params.scale;
  float p = 1.0f / (1.0f + expf(-(l1 - l0) * s));  // softmax de 2 classes (o zero-point se cancela em l1 - l0)
  bool queda = l1 > l0;
  eventos++; quedas += queda;
  Serial.printf("[evento %d] pico %.2f g -> %s (p_queda = %.2f, logits [%d, %d], %.1f ms) n=%ld\n",
                eventos, mag[pico & (RB - 1)], queda ? "QUEDA" : "atividade normal", p, l0, l1, dt / 1000.0, pico);
  if (queda) alarme();
}

void nova_amostra(const float g[3]) {
  n++;
  int idx = n & (RB - 1);
  for (int i = 0; i < 3; i++) buf[idx][i] = R[i][0] * g[0] + R[i][1] * g[1] + R[i][2] * g[2];
  mag[idx] = sqrtf(buf[idx][0] * buf[idx][0] + buf[idx][1] * buf[idx][1] + buf[idx][2] * buf[idx][2]);
  if (mag[idx] > pico_status) pico_status = mag[idx];
  Serial.printf("D,%ld,%.3f,%.3f,%.3f\n", n, buf[idx][0], buf[idx][1], buf[idx][2]);

  // gatilho, igual a find_events() do treino
  while (pendente < 0 && scan <= n) {
    if (mag[scan & (RB - 1)] > TRIGGER_G) {
      if (n < scan + SEARCH_SAMPLES - 1) break;  // espera as próximas 25 amostras
      long j = scan; float mx = mag[scan & (RB - 1)];
      for (long k = scan; k < scan + SEARCH_SAMPLES; k++)
        if (mag[k & (RB - 1)] > mx) { mx = mag[k & (RB - 1)]; j = k; }
      pendente = j;
      scan = j + REFRACT_SAMPLES;
    } else {
      scan++;
    }
  }
  if (pendente >= 0 && n >= pendente + POST_SAMPLES - 1) {
    if (pendente - PRE_SAMPLES >= 0) classifica(pendente);
    pendente = -1;
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  pinMode(PINO_BUZZER, OUTPUT);
  Wire.begin(21, 22);
  Wire.setClock(400000);
  Serial.println("\n=== Detector de queda ao vivo (MPU6050 + CNN int8) ===");

  escreve(0x6B, 0x01);  // acorda, clock do giroscópio X
  escreve(0x1A, 0x03);  // DLPF ~44 Hz
  escreve(0x19, 0x04);  // 1 kHz / (1+4) = 200 Hz
  escreve(0x1C, 0x18);  // ±16 g
  delay(100);

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter si(tflite::GetModel(g_model), resolver, tensor_arena, kTensorArenaSize);
  interpreter = &si;
  if (interpreter->AllocateTensors() != kTfLiteOk) { Serial.println("AllocateTensors falhou"); while (1) delay(1000); }
  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.printf("CNN carregada (arena %u bytes). Gatilho %.1f g, janela %d amostras a %d Hz.\n",
                (unsigned)interpreter->arena_used_bytes(), TRIGGER_G, WINDOW, FS_HZ);
  calibra();
}

void loop() {
  toca_alarme();
  static uint32_t prox = micros();
  static float acc[3] = {0, 0, 0};
  static int cnt = 0;
  static uint32_t ultimo_status = 0;

  if (Serial.available()) {
    char ch = Serial.read();
    if (ch == 'c') { calibra(); n = -1; scan = 0; pendente = -1; cnt = 0; acc[0] = acc[1] = acc[2] = 0; prox = micros(); }
  }

  if ((int32_t)(micros() - prox) < 0) return;
  prox += PERIODO_US;
  if ((int32_t)(micros() - prox) > (int32_t)(20 * PERIODO_US)) prox = micros();  // depois da CNN/alarme, ressincroniza

  float g[3];
  if (!le_acc(g)) return;
  for (int k = 0; k < 3; k++) acc[k] += g[k];
  if (++cnt == MEDIA) {
    float m[3] = {acc[0] / MEDIA, acc[1] / MEDIA, acc[2] / MEDIA};
    acc[0] = acc[1] = acc[2] = 0; cnt = 0;
    nova_amostra(m);
  }

  if (millis() - ultimo_status > 3000) {
    ultimo_status = millis();
    if (n >= 0) {
      int i = n & (RB - 1);
      Serial.printf("(ativo) a = [%.2f, %.2f, %.2f] g, maior |a| nos ultimos 3 s = %.2f g, eventos %d, quedas %d\n",
                    buf[i][0], buf[i][1], buf[i][2], pico_status, eventos, quedas);
      pico_status = 0;
    }
  }
}
