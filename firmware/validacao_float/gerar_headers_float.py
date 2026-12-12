"""Gera os headers do sketch validacao_float: o modelo float32 (sem quantização) e as janelas de teste em float.

Serve para comparar, na própria ESP32, o modelo original (float32) com o otimizado (int8) nas mesmas 20 janelas
do teste do SisFall que o sketch validacao_tflm usa.

Entradas (geradas pelo notebook detector_queda.ipynb):
  modelos/test_windows.h                          20 janelas quantizadas em int8, rótulos e classe esperada do int8
  modelos/model_data.h                            escala e zero-point da entrada int8 (INPUT_SCALE, INPUT_ZERO_POINT)
  modelos/tf_model/fall_cnn_float_float32.tflite  modelo float32 convertido pelo onnx2tf
Saídas (na pasta deste script, ao lado do .ino):
  model_data.h     o .tflite float32 como vetor C
  test_windows.h   as 20 janelas desquantizadas para float (em g), os rótulos e a saída do float32 no PC

Uso, de qualquer pasta:
  uv run --with ai-edge-litert --with numpy python projeto/firmware/validacao_float/gerar_headers_float.py
"""
import os
import re

import numpy as np
from ai_edge_litert.interpreter import Interpreter

AQUI = os.path.dirname(os.path.abspath(__file__))
PROJETO = os.path.dirname(os.path.dirname(AQUI))
MODELOS = os.path.join(PROJETO, "modelos")
TFLITE = os.path.join(MODELOS, "tf_model", "fall_cnn_float_float32.tflite")
N_JANELAS, AMOSTRAS, CANAIS = 20, 150, 3


def le_vetor(fonte, nome):
    """Lê um vetor C 'tipo nome[N] = { ... };' de um header e devolve como array de inteiros."""
    m = re.search(nome + r"\[\d+\] = \{(.*?)\};", fonte, re.S)
    return np.array([int(v) for v in m.group(1).replace("\n", "").split(",") if v.strip()])


def le_define(fonte, nome):
    """Lê o valor de '#define NOME valor' (aceita o sufixo f dos floats em C)."""
    return float(re.search(rf"#define {nome} (-?[\d.]+)f?", fonte).group(1))


def vetor_c(nome, valores, tipo, formato, por_linha=12):
    """Escreve um vetor como declaração C, com por_linha valores em cada linha."""
    v = [formato(x) for x in valores]
    linhas = [", ".join(v[j:j + por_linha]) for j in range(0, len(v), por_linha)]
    return f"const {tipo} {nome}[{len(v)}] = {{\n  " + ",\n  ".join(linhas) + "\n};\n"


# 1. Janelas int8 do teste e os parâmetros de quantização da entrada
fonte_testes = open(os.path.join(MODELOS, "test_windows.h")).read()
fonte_modelo = open(os.path.join(MODELOS, "model_data.h")).read()
janelas_int8 = le_vetor(fonte_testes, "test_windows")
rotulos = le_vetor(fonte_testes, "test_labels")
esperado_int8 = le_vetor(fonte_testes, "test_expected")
escala = le_define(fonte_modelo, "INPUT_SCALE")
zero_point = int(le_define(fonte_modelo, "INPUT_ZERO_POINT"))

# 2. Desquantiza para float (em g): x = (q - Z) * S. Assim o float32 recebe a mesma entrada que o int8 recebeu.
janelas = ((janelas_int8 - zero_point) * escala).astype(np.float32).reshape(N_JANELAS, AMOSTRAS, CANAIS)

# 3. Roda o float32 no PC para ter a saída esperada que a ESP32 tem que repetir
interp = Interpreter(model_path=TFLITE)
interp.allocate_tensors()
ent, sai = interp.get_input_details()[0], interp.get_output_details()[0]
logits = []
for k in range(N_JANELAS):
    interp.set_tensor(ent["index"], janelas[k:k + 1])
    interp.invoke()
    logits.append(interp.get_tensor(sai["index"])[0])
logits = np.array(logits)
classes = logits.argmax(axis=1)
print(f"float32 no PC: igual ao int8 em {(classes == esperado_int8).sum()}/{N_JANELAS}, "
      f"acerta o rótulo em {(classes == rotulos).sum()}/{N_JANELAS}")

# 4. model_data.h: o arquivo .tflite inteiro como vetor de bytes (alinhado em 16 bytes, como o TFLM exige)
modelo = open(TFLITE, "rb").read()
with open(os.path.join(AQUI, "model_data.h"), "w") as f:
    f.write("// Modelo float32 (sem quantização) do detector de queda, para comparar com o int8 na ESP32.\n"
            "// Gerado de modelos/tf_model/fall_cnn_float_float32.tflite (saída do onnx2tf).\n"
            "#pragma once\n#include <stdint.h>\n\n#define WINDOW 150\n#define N_CH 3\n\n")
    f.write("alignas(16) " + vetor_c("g_model", modelo, "unsigned char", str, 16))
    f.write(f"const unsigned int g_model_len = {len(modelo)};\n")

# 5. test_windows.h: janelas em float, rótulos, classe e logits esperados do float32
with open(os.path.join(AQUI, "test_windows.h"), "w") as f:
    f.write("// As mesmas 20 janelas do test_windows.h, desquantizadas para float (em g), e a saída esperada do\n"
            "// modelo float32 no PC (ai_edge_litert) para essas entradas.\n"
            f"#pragma once\n#include <stdint.h>\n\n#define N_TEST_WINDOWS {N_JANELAS}\n")
    f.write(vetor_c("test_windows", janelas.ravel(), "float", lambda x: f"{x:.7e}f", 10))
    f.write(vetor_c("test_labels", rotulos, "uint8_t", str, 20))
    f.write(vetor_c("test_expected", classes, "uint8_t", str, 20))
    f.write(vetor_c("test_logits", logits.ravel(), "float", lambda x: f"{x:.6e}f", 10))
print(f"modelo: {len(modelo)} bytes; headers gravados em {AQUI}")
