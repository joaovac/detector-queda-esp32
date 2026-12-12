// Mesma validação do validacao_tflm, mas com o modelo ORIGINAL em float32 (sem quantização),
// para comparar latência e memória float x int8 na ESP32 (prometido na proposta).
// Entradas: as mesmas 20 janelas, desquantizadas para float. Headers gerados por gerar_headers_float.py.
// Monitor Serial a 115200.

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "test_windows.h"

constexpr int kTensorArenaSize = 64 * 1024;  // folga; o valor usado de verdade é impresso abaixo
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

void para(const char* msg) {
  Serial.println(msg);
  while (true) delay(1000);
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  Serial.println("\n=== Validacao ESP32 x PC: CNN de queda (TFLite FLOAT32) ===");

  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) para("Versao do schema do modelo diferente da biblioteca!");

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  size_t heap_antes = ESP.getFreeHeap();
  if (interpreter->AllocateTensors() != kTfLiteOk) para("AllocateTensors() falhou (aumente kTensorArenaSize)");

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.printf("Entrada: %d dims [", input->dims->size);
  for (int i = 0; i < input->dims->size; i++) Serial.printf("%d%s", input->dims->data[i], i + 1 < input->dims->size ? "," : "]");
  Serial.printf("  tipo=%d (1 = float32)\n", input->type);
  Serial.printf("Saida: %d valores\n", output->dims->data[output->dims->size - 1]);
  if (input->bytes != WINDOW * N_CH * sizeof(float)) para("Tamanho da entrada diferente de WINDOW*N_CH!");

  Serial.printf("Modelo (flash): %u bytes\n", g_model_len);
  Serial.printf("Arena usada: %u bytes (de %d)\n", (unsigned)interpreter->arena_used_bytes(), kTensorArenaSize);
  Serial.printf("Heap livre: %u bytes (antes de alocar: %u)\n", (unsigned)ESP.getFreeHeap(), (unsigned)heap_antes);
  Serial.printf("CPU: %u MHz\n\n", (unsigned)getCpuFrequencyMhz());

  Serial.println("jan  rotulo  esperado(PC)  ESP32  logits(float)        tempo(us)");
  int iguais = 0, acertos = 0;
  uint32_t t_total = 0, t_min = UINT32_MAX, t_max = 0;
  float dif_max = 0;

  for (int w = 0; w < N_TEST_WINDOWS; w++) {
    memcpy(input->data.f, &test_windows[w * WINDOW * N_CH], WINDOW * N_CH * sizeof(float));

    uint32_t t0 = micros();
    if (interpreter->Invoke() != kTfLiteOk) para("Invoke() falhou");
    uint32_t dt = micros() - t0;

    float l0 = output->data.f[0], l1 = output->data.f[1];
    dif_max = max(dif_max, max(fabsf(l0 - test_logits[2 * w]), fabsf(l1 - test_logits[2 * w + 1])));
    int pred = (l1 > l0) ? 1 : 0;  // argmax, igual ao PC
    iguais += (pred == test_expected[w]);
    acertos += (pred == test_labels[w]);
    t_total += dt; t_min = min(t_min, dt); t_max = max(t_max, dt);

    Serial.printf("%3d  %6s  %12s  %5s  [%7.3f,%7.3f]   %8u %s\n", w,
                  test_labels[w] ? "queda" : "ADL", test_expected[w] ? "queda" : "ADL", pred ? "queda" : "ADL",
                  l0, l1, (unsigned)dt, pred == test_expected[w] ? "" : "  <-- DIFERENTE DO PC");
  }

  Serial.println();
  Serial.printf("Concorda com o PC: %d/%d\n", iguais, N_TEST_WINDOWS);
  Serial.printf("Acerta o rotulo:   %d/%d\n", acertos, N_TEST_WINDOWS);
  Serial.printf("Maior diferenca de logit para o PC: %.6f\n", dif_max);
  Serial.printf("Latencia: media %.2f ms, min %.2f ms, max %.2f ms\n",
                t_total / 1000.0 / N_TEST_WINDOWS, t_min / 1000.0, t_max / 1000.0);
  Serial.println(iguais == N_TEST_WINDOWS ? "\nOK: ESP32 = PC" : "\nATENCAO: ha diferencas com o PC");
}

void loop() {}
