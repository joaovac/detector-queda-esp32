// Medição de energia por inferência: float32 x int8 na ESP32.
//
// A placa repete um ciclo de 3 fases de 20 s. No começo de cada fase o buzzer avisa qual é:
//   1 bip  -> PARADO  : CPU só esperando (referência I0)
//   2 bips -> INT8    : a rede int8 rodando sem parar (I8)
//   3 bips -> FLOAT32 : a rede float rodando sem parar (If)
// Depois dos bips há 2 s de espera antes de a fase começar, para o bip não entrar na leitura.
// Leia a corrente no visor da fonte (ou do multímetro em série) no meio de cada fase.
//
// Energia por inferência = (I_fase - I0) x V x tempo da inferência
//   (tempo: 39,7 ms no int8 e 190,5 ms no float, medidos nos sketches de validação;
//    com o USB ligado, este sketch também imprime o tempo medido em cada fase).
//
// Alimentação para medir: USB DESCONECTADO, fonte de 5,0 V no pino 5V/VIN e GND.
// Buzzer: + no D23, - no GND (mesma montagem do detector).

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_int8.h"   // g_model_int8 (o mesmo do detector)
#include "model_float.h"  // g_model_float (modelo original, sem quantização)

const int PINO_BUZZER = 23;
const uint32_t DURACAO_FASE_MS = 20000;
const uint32_t ESPERA_APOS_BIP_MS = 2000;

constexpr int kArenaInt8 = 12 * 1024;   // usa ~6,5 KB
constexpr int kArenaFloat = 32 * 1024;  // usa ~22 KB
alignas(16) static uint8_t arena_int8[kArenaInt8];
alignas(16) static uint8_t arena_float[kArenaFloat];

tflite::MicroInterpreter* rede_int8 = nullptr;
tflite::MicroInterpreter* rede_float = nullptr;

void para(const char* msg) {
  Serial.println(msg);
  while (true) { tone(PINO_BUZZER, 500, 1000); delay(3000); }  // bip grave longo = erro
}

void bips(int n) {
  for (int i = 0; i < n; i++) {
    tone(PINO_BUZZER, 2000, 150);
    delay(150);
    noTone(PINO_BUZZER);
    delay(250);
  }
}

tflite::MicroInterpreter* cria_rede(const unsigned char* modelo, uint8_t* arena, int tamanho) {
  static tflite::AllOpsResolver resolver;
  const tflite::Model* m = tflite::GetModel(modelo);
  if (m->version() != TFLITE_SCHEMA_VERSION) para("Versao do schema diferente da biblioteca");
  auto* r = new tflite::MicroInterpreter(m, resolver, arena, tamanho);
  if (r->AllocateTensors() != kTfLiteOk) para("AllocateTensors() falhou");
  // entrada qualquer: o tempo da inferência não depende dos valores
  memset(r->input(0)->data.raw, 0, r->input(0)->bytes);
  return r;
}

// roda a fase e devolve quantas inferências fez
uint32_t fase(const char* nome, int n_bips, tflite::MicroInterpreter* rede) {
  bips(n_bips);
  delay(ESPERA_APOS_BIP_MS);
  Serial.printf("fase %s (%d bip%s): leia a corrente agora\n", nome, n_bips, n_bips > 1 ? "s" : "");
  uint32_t n = 0, t0 = millis();
  while (millis() - t0 < DURACAO_FASE_MS) {
    if (rede) {
      if (rede->Invoke() != kTfLiteOk) para("Invoke() falhou");
      n++;
    } else {
      delay(10);
    }
  }
  if (rede) Serial.printf("  %u inferencias em %u ms -> %.2f ms cada\n", (unsigned)n,
                          (unsigned)DURACAO_FASE_MS, (float)DURACAO_FASE_MS / n);
  return n;
}

void setup() {
  Serial.begin(115200);
  pinMode(PINO_BUZZER, OUTPUT);
  delay(1000);
  Serial.println("\n=== Medicao de energia: parado / int8 / float32 ===");
  rede_int8 = cria_rede(g_model_int8, arena_int8, kArenaInt8);
  rede_float = cria_rede(g_model_float, arena_float, kArenaFloat);
  Serial.printf("arena int8 %u B, arena float %u B, CPU %u MHz\n",
                (unsigned)rede_int8->arena_used_bytes(), (unsigned)rede_float->arena_used_bytes(),
                (unsigned)getCpuFrequencyMhz());
}

void loop() {
  fase("PARADO", 1, nullptr);
  fase("INT8", 2, rede_int8);
  fase("FLOAT32", 3, rede_float);
}
