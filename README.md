# Detecção de quedas de idosos em uma ESP32

Projeto final da disciplina IA Embarcada (SSC5984, ICMC/USP, 2/2026).

Uma CNN 1D treinada com a base pública SisFall, quantizada para int8 e executada na própria ESP32 com
TensorFlow Lite Micro, lendo um acelerômetro MPU6050 preso à cintura. A detecção é em cascata: um gatilho de 2 g
encontra os impactos e só então a rede classifica os 3 s de sinal em volta de cada um (1 s antes, 2 s depois).
Na queda, o buzzer apita.

## Resultados

| | F1 (teste do SisFall) | Latência na ESP32 | Modelo | Energia por inferência |
|---|---|---|---|---|
| Só limiar (sem IA) | 0,535 | — | — | — |
| CNN float32 | 0,974 | 190,5 ms | 39,6 KB | 20,9 mJ |
| CNN int8 (TFLite Micro) | 0,972 | 39,7 ms | 15,4 KB | 4,2 mJ |

O teste do SisFall usa voluntários que não participaram do treino. Na ESP32, as 20 janelas de validação deram a
mesma resposta que no computador. A energia foi medida com fonte de bancada e multímetro em série.

## Estrutura

| Caminho | O que é |
|---|---|
| `detector_queda.ipynb` | treino e otimização: dados do SisFall, linha de base por limiar, CNN float, poda, quantização dinâmica (DQ), PTQ e QAT, exportação para ONNX, TFLite int8 e headers C (já executado, com as saídas) |
| `modelos/` | modelos exportados: PyTorch (`.pth`), ONNX float e int8, TFLite int8, `tf_model/fall_cnn_float_float32.tflite` (modelo float32 para a ESP32, saída do onnx2tf), `model_data.h` e `test_windows.h` |
| `firmware/validacao_tflm/` | roda 20 janelas do teste do SisFall na ESP32 com o modelo int8 e compara com o computador; mede latência e memória (não precisa do sensor) |
| `firmware/validacao_float/` | a mesma validação com o modelo float32, para comparar float × int8 na placa; headers gerados por `gerar_headers_float.py` |
| `firmware/medicao_energia/` | ciclo parado / int8 / float32 (1, 2 e 3 bips, 20 s cada) para medir a corrente de cada fase |
| `firmware/teste_montagem/` | confere a montagem: MPU6050 no I²C e buzzer |
| `firmware/detector_ao_vivo/` | **o detector**: MPU6050 → gatilho de 2 g → janela de 3 s → CNN int8 → buzzer |
| `firmware/visualizador.py` | gráfico ao vivo no computador, lendo a serial da ESP32 |
| `testes/` | eventos registrados pelo visualizador nos testes com o protótipo (tentativas finais; as repetições estão explicadas na seção 4.5 do relatório) |
| `relatorio/relatorio.pdf` | relatório do trabalho |
| `slides/slides.pdf` | slides da apresentação |

## Como reproduzir

**Treino.** Abra `detector_queda.ipynb` no Google Colab: ele instala os pacotes e baixa o SisFall sozinho. Para rodar
localmente, aponte `SISFALL_DIR` para a pasta da base.

**Montagem.** MPU6050 (módulo GY-521): VCC → 3V3, GND → GND, SDA → D21, SCL → D22. Buzzer: + → D23, − → GND.
O sensor fica na cintura com a pessoa em pé; a orientação é calibrada na partida.

**Firmware.** Arduino IDE 2 com o pacote de placas `esp32` (Espressif) e a biblioteca `Chirale_TensorFlowLite`
(Library Manager). Placa "ESP32 Dev Module". Abra o `.ino` desejado e grave. Os `model_data.h` dentro de cada
sketch são cópias de `modelos/model_data.h`, porque a IDE exige o arquivo na pasta do sketch; se o modelo for
retreinado, copie de novo.

**Calibração.** Ao ligar (ou apertar o botão EN), segure a placa em pé e parada: 1 bip, cerca de 3 s, 2 bips.
Pela serial (115200), o caractere `c` recalibra.

**Visualizador.** Com a placa no USB e o Monitor Serial da IDE fechado, a partir da pasta do repositório
(o [uv](https://docs.astral.sh/uv/) instala matplotlib, PyQt6 e pyserial sozinho):

```
uv run firmware/visualizador.py              # demonstração: gráficos e botão Calibrar
uv run firmware/visualizador.py --testes     # roteiro de 21 movimentos do SisFall, um por vez
uv run firmware/visualizador.py /dev/ttyUSB0 # outra porta serial (padrão: /dev/ttyACM0)
```

## Base de dados

SisFall: A. Sucerquia, J. D. López e J. F. Vargas-Bonilla, "SisFall: A Fall and Movement Dataset", *Sensors*,
17(1):198, 2017. Como o site original está fora do ar, o notebook baixa a base de um espelho no GitHub.
