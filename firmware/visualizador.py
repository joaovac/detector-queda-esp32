# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "pyqt6", "pyserial"]
# ///
"""Visualizador ao vivo do detector de queda (ESP32 + MPU6050 + CNN int8).

Lê a serial do firmware detector_ao_vivo e mostra, em tempo real:
  - no topo: a última decisão da rede (normal / queda), com a chance de queda e o tempo de inferência na ESP32;
  - gráfico 1: a força do movimento |a| (g), a linha do gatilho de 2 g e a janela de 3 s que a rede analisou;
  - gráfico 2: a inclinação do corpo (0° = em pé, 90° = deitado), calculada do eixo vertical do modelo;
  - à direita: os últimos eventos (apresentação) ou o roteiro de testes (testes).

Dois modos:
  uv run firmware/visualizador.py            apresentação: só o botão Calibrar (tecla c)
  uv run firmware/visualizador.py --testes   testes: roteiro na tela, um teste por vez
No modo de testes, o rótulo vem do roteiro (você sabe o que fez): faça o movimento, volte a ficar em pé e parado,
e clique em "Próximo" (tecla →). "Voltar" (←) volta um teste; "Refazer" (r) apaga os eventos do teste atual.
Um teste de queda conta como acerto se a rede disse QUEDA em algum evento dele; um teste normal, se ela não disse
QUEDA em nenhum (sem evento também é acerto). Tudo vai para testes/testes_<data>_<hora>.csv.

Porta: a padrão é /dev/ttyACM0; outra pode ir como argumento (ex.: /dev/ttyUSB0).
"""
import csv
import datetime as dt
import math
import os
import re
import sys
import threading
import time
from collections import deque

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import serial

for k in ("keymap.quit", "keymap.back", "keymap.forward", "keymap.home", "keymap.save", "keymap.grid",
          "keymap.yscale", "keymap.xscale", "keymap.pan", "keymap.zoom"):
    plt.rcParams[k] = []                              # c, r, ← e → são nossos

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
TESTES = "--testes" in sys.argv
PORTA = ARGS[0] if ARGS else "/dev/ttyACM0"
FS = 50
SEG = 10                      # segundos visíveis
PRE, POST = 50, 100           # janela da CNN em volta do pico (amostras)
GATILHO = 2.0

# cores (paleta de referência do skill dataviz, modo claro)
SUPERFICIE = "#ffffff"
TEXTO = "#191919"
TEXTO_2 = "#666666"
GRADE = "#e6e6e6"
SERIE = "#257de0"             # uma série por gráfico: azul
BOM = "#0aac23"               # status good
CRITICO = "#dc3c3d"           # status critical
TEXTO_BOM = "#006c10"         # verde para texto (contraste no branco)

# ---------------------------------------------------------------- roteiro (códigos do SisFall)
# (código, real, nome curto, instrução). Quedas sempre na cama, por segurança.
ROTEIRO = [
    ("D02", "normal", "andar rápido", "Ande rápido uns 5 passos e pare, em pé."),
    ("D03", "normal", "correr", "Corra devagar (trote) uns 5 passos e pare, em pé."),
    ("D08", "normal", "sentar rápido", "Sente rápido numa cadeira e levante rápido."),
    ("D10", "normal", "sentar cadeira baixa", "Sente rápido numa cadeira baixa (ou na beira da cama) e levante."),
    ("D11", "normal", "desabar na cadeira", "Sentado, tente levantar e desabe de volta na cadeira. Levante."),
    ("D13", "normal", "deitar rápido", "Sentado na beira da cama, deite rápido. Espere 2 s e levante."),
    ("D15", "normal", "agachar", "Agache dobrando os joelhos e levante."),
    ("D16", "normal", "curvar o tronco", "Curve o tronco sem dobrar os joelhos (pegar algo no chão) e volte."),
    ("D18", "normal", "tropeçar", "Andando, tropece de leve sem cair e continue em pé."),
    ("D19", "normal", "pular de leve", "Dê um pulinho, como para alcançar algo no alto."),
    ("F01", "queda", "escorregar: frente", "Na cama: de pé ao lado dela, caia de frente nela."),
    ("F02", "queda", "escorregar: costas", "Na cama: de pé de costas para ela, caia de costas."),
    ("F03", "queda", "escorregar: lado", "Na cama: de pé ao lado dela, caia de lado."),
    ("F06", "queda", "desmaio", "Na cama: de pé, 'desmaie' e desabe na cama."),
    ("F08", "queda", "levantar: frente", "Sentado na cadeira junto à cama, levante e caia de frente na cama."),
    ("F09", "queda", "levantar: lado", "Sentado na cadeira junto à cama, levante e caia de lado na cama."),
    ("F10", "queda", "sentar: frente", "De pé, vá sentar e caia de frente na cama."),
    ("F12", "queda", "sentar: lado", "De pé, vá sentar e caia de lado na cama."),
    ("F13", "queda", "da cadeira: frente", "Sentado na cadeira junto à cama, 'adormeça' e caia de frente."),
    ("F15", "queda", "da cadeira: lado", "Sentado na cadeira junto à cama, 'adormeça' e caia de lado."),
    ("cama", "queda", "da cama, deitado", "Deitado na beira da cama, role e caia para fora (com colchão ou almofadas no chão)."),
]

N = FS * SEG
amostras = deque(maxlen=N)    # (n, |a|, inclinação em graus)
eventos = deque(maxlen=30)
trava = threading.Lock()
estado = {"modo": "espera", "ultimo": None, "t_dado": 0.0, "incl": 0.0, "msg": "",
          "n": -1}
# testes: eventos de cada teste, quais já foram concluídos, teste atual e o histórico (amostra de início, teste),
# para que um evento que chega depois do clique em "Próximo" vá para o teste em que o pico aconteceu
testes = {"ev": [[] for _ in ROTEIRO], "feito": set(), "atual": 0, "hist": [(-1, 0)]}

RE_EV = re.compile(r"\[evento (\d+)\] pico ([\d.]+) g -> (QUEDA|atividade normal) \(p_queda = ([\d.]+).*?([\d.]+) ms\) n=(-?\d+)")


def br(x, casas=1):
    return f"{x:.{casas}f}".replace(".", ",")


AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA_TESTES = os.path.join(AQUI, "..", "testes")
CSV = os.path.join(PASTA_TESTES, f"testes_{dt.datetime.now():%Y%m%d_%H%M}.csv")


def resultado(i):
    """(acertou, texto) do teste i, ou None se ainda não tem nada para julgar."""
    evs = testes["ev"][i]
    real = ROTEIRO[i][1]
    if not evs:
        if i not in testes["feito"]:
            return None
        return (real == "normal", "sem evento" if real == "normal" else "não disparou")
    disse_queda = any(e["queda"] for e in evs)
    return (disse_queda == (real == "queda"), "rede: QUEDA" if disse_queda else "rede: normal")


def salva_csv():
    """Reescreve o CSV inteiro (uma linha por evento; teste sem evento ganha uma linha vazia)."""
    if not TESTES:
        return
    os.makedirs(PASTA_TESTES, exist_ok=True)
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["teste", "codigo", "atividade", "real", "evento", "hora", "pico_g", "rede", "p_queda",
                    "latencia_ms", "acertou_teste"])
        for i, (cod, real, nome, _) in enumerate(ROTEIRO):
            r = resultado(i)
            if r is None:
                continue
            ac = "sim" if r[0] else "nao"
            if not testes["ev"][i]:
                w.writerow([i + 1, cod, nome, real, "", "", "", "sem evento", "", "", ac])
            for e in testes["ev"][i]:
                w.writerow([i + 1, cod, nome, real, e["num"], e["hora"], e["pico"],
                            "queda" if e["queda"] else "normal", e["p"], e["ms"], ac])


ser = serial.Serial()
ser.port, ser.baudrate, ser.timeout = PORTA, 115200, 0.2
ser.dtr = ser.rts = False     # abrir a porta não reinicia a placa
ser.open()


def le_serial():
    buf = b""
    incl_suave = deque(maxlen=5)
    while True:
        buf += ser.read(4096)
        while b"\n" in buf:
            linha, buf = buf.split(b"\n", 1)
            s = linha.decode(errors="replace").strip()
            if not s:
                continue
            if s.startswith("D,"):
                try:
                    _, n, x, y, z = s.split(",")
                    n, x, y, z = int(n), float(x), float(y), float(z)
                except ValueError:
                    continue
                mag = math.sqrt(x * x + y * y + z * z)
                with trava:
                    # inclinação: ângulo entre a aceleração e o "para baixo" do modelo (0, -1, 0);
                    # em queda livre (|a| pequeno) o ângulo não tem sentido, então mantém o anterior
                    if mag > 0.4:
                        incl_suave.append(math.degrees(math.acos(max(-1.0, min(1.0, -y / mag)))))
                        estado["incl"] = sum(incl_suave) / len(incl_suave)
                    amostras.append((n, mag, estado["incl"]))
                    estado["t_dado"] = time.time()
                    estado["n"] = n
            elif s == "CALIBRADO":
                with trava:
                    amostras.clear(); eventos.clear()
                    estado["modo"], estado["msg"] = "espera", "Calibrado. Detector ativo."
                    estado["n"] = -1
                    testes["hist"] = [(-1, testes["atual"])]   # a placa recomeça a contar as amostras
            elif s.startswith("Calibrando"):
                with trava:
                    estado["modo"], estado["msg"] = "calibrando", ""
            elif m := RE_EV.search(s):
                ev = dict(num=int(m[1]), pico=float(m[2]), queda=m[3] == "QUEDA", p=float(m[4]),
                          ms=float(m[5]), n=int(m[6]), hora=dt.datetime.now().strftime("%H:%M:%S"), t=time.time())
                with trava:
                    eventos.append(ev)
                    estado["ultimo"] = ev
                    estado["modo"] = "queda" if ev["queda"] else "normal"
                    estado["msg"] = ""
                    if TESTES:
                        dono = testes["hist"][0][1]
                        for n_ini, i in testes["hist"]:
                            if n_ini <= ev["n"]:
                                dono = i
                        ev["teste"] = dono
                        testes["ev"][dono].append(ev)
                        salva_csv()
                print(s)
            elif not s.startswith("(ativo)"):
                print(s)


threading.Thread(target=le_serial, daemon=True).start()

# ---------------------------------------------------------------- layout
# apresentação: letras maiores, porque a tela vai para um projetor pequeno
F = dict(base=11, titulo=12, status=28, detalhe=13, lista=10, marca=10, info=11) if TESTES else \
    dict(base=15, titulo=16, status=38, detalhe=17, lista=15, marca=14, info=14)
plt.rcParams.update({"font.size": F["base"], "text.color": TEXTO, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2,
                     "ytick.color": TEXTO_2, "axes.edgecolor": GRADE, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(13, 8.5 if TESTES else 8), facecolor=SUPERFICIE)
fig.canvas.manager.set_window_title("Detector de queda — ESP32 ao vivo" + ("  (testes)" if TESTES else ""))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 2.2, 1.5], width_ratios=[2.5 if TESTES else 2.4, 1],
                      left=0.07, right=0.98, top=0.97, bottom=0.25 if TESTES else 0.2, hspace=0.45,
                      wspace=0.12 if TESTES else 0.14)

# painel de status
ax_st = fig.add_subplot(gs[0, :]); ax_st.axis("off")
caixa = plt.Rectangle((0, 0), 1, 1, transform=ax_st.transAxes, facecolor="#f4f4f4", edgecolor="none")
ax_st.add_patch(caixa)
t_status = ax_st.text(0.02, 0.62, "", fontsize=F["status"], fontweight="bold", va="center", transform=ax_st.transAxes)
t_detalhe = ax_st.text(0.02, 0.2, "", fontsize=F["detalhe"], color=TEXTO_2, va="center", transform=ax_st.transAxes)
t_conexao = ax_st.text(0.98, 0.62, "", fontsize=F["info"], ha="right", va="center", transform=ax_st.transAxes)

# gráfico 1: força do movimento
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_title("Força do movimento  |a|  (g)", loc="left", fontsize=F["titulo"], color=TEXTO, pad=6)
l_mag, = ax1.plot([], [], color=SERIE, lw=2)
ax1.axhline(GATILHO, ls=(0, (4, 3)), color=TEXTO_2, lw=1.2)
ax1.text(1.0, GATILHO, " gatilho\n 2 g", transform=ax1.get_yaxis_transform(), va="center", ha="left",
         fontsize=F["marca"], color=TEXTO_2, clip_on=False)
ax1.set_xlim(-SEG, 0); ax1.set_ylim(0, 6)
ax1.tick_params(labelbottom=False)

# gráfico 2: inclinação
ax2 = fig.add_subplot(gs[2, 0], sharex=ax1)
ax2.set_title("Inclinação do corpo  (0° = em pé, 90° = deitado)", loc="left", fontsize=F["titulo"], color=TEXTO, pad=6)
ax2.axhspan(0, 30, color="#f4f4f4", lw=0); ax2.axhspan(60, 120, color="#f4f4f4", lw=0)
ax2.text(-SEG + 0.15, 15, "em pé", va="center", fontsize=F["marca"], color=TEXTO_2)
ax2.text(-SEG + 0.15, 90, "deitado", va="center", fontsize=F["marca"], color=TEXTO_2)
l_inc, = ax2.plot([], [], color=SERIE, lw=2)
ax2.set_ylim(0, 180); ax2.set_yticks([0, 45, 90, 135, 180])
ax2.set_yticklabels(["0°", "45°", "90°", "135°", "180°"])
ax2.set_xlabel("segundos  (0 = agora)")

for a in (ax1, ax2):
    a.set_facecolor(SUPERFICIE)
    a.grid(axis="y", color=GRADE, lw=0.8); a.set_axisbelow(True)
    for lado in ("top", "right"):
        a.spines[lado].set_visible(False)

# coluna da direita: últimos eventos (apresentação) ou roteiro (testes)
ax_ev = fig.add_subplot(gs[1:, 1]); ax_ev.axis("off")
ax_ev.text(0.04, 1.0, "Roteiro de testes" if TESTES else "Últimos eventos", fontsize=F["titulo"], fontweight="bold",
           va="top", transform=ax_ev.transAxes)
t_lista = ax_ev.text(0.04, 0.92, "", fontsize=9 if TESTES else F["lista"], va="top", family="DejaVu Sans Mono",
                     transform=ax_ev.transAxes, linespacing=1.35 if TESTES else 1.6)
t_placar = ax_ev.text(0.04, -0.02, "", fontsize=11, va="top", transform=ax_ev.transAxes, linespacing=1.5)


# cartão do teste atual (só no modo de testes)
if TESTES:
    fig.patches.append(plt.Rectangle((0.06, 0.095), 0.92, 0.1, transform=fig.transFigure, facecolor="#eef3fb",
                                     edgecolor="none", zorder=-1))
    t_teste = fig.text(0.075, 0.168, "", fontsize=16, fontweight="bold", va="center")
    t_instr = fig.text(0.075, 0.122, "", fontsize=12, va="center", color=TEXTO)

marcas = []


def atualiza(_):
    with trava:
        dados = list(amostras); evs = list(eventos); st = dict(estado)

    # status
    modo, ev = st["modo"], st["ultimo"]
    if modo == "queda":
        t_status.set_text("⚠  QUEDA DETECTADA"); t_status.set_color(CRITICO); caixa.set_facecolor("#fbe7e7")
    elif modo == "normal":
        t_status.set_text("✓  ATIVIDADE NORMAL"); t_status.set_color(TEXTO_BOM); caixa.set_facecolor("#e5f5e8")
    elif modo == "calibrando":
        t_status.set_text("Calibrando…  segure em pé, parado"); t_status.set_color(TEXTO); caixa.set_facecolor("#f4f4f4")
    else:
        t_status.set_text("Monitorando…"); t_status.set_color(TEXTO); caixa.set_facecolor("#f4f4f4")
    if st["msg"]:
        t_detalhe.set_text(st["msg"])
    elif ev and modo in ("queda", "normal"):
        if TESTES:
            t_detalhe.set_text(f"chance de queda {br(100 * ev['p'], 0)}%   ·   pico {br(ev['pico'])} g   ·   "
                               f"decidido pela CNN na ESP32 em {br(ev['ms'])} ms")
        else:
            t_detalhe.set_text(f"há {int(time.time() - ev['t'])} s   ·   chance de queda {br(100 * ev['p'], 0)}%"
                               f"   ·   decidido na ESP32 em {br(ev['ms'], 0)} ms")
    else:
        t_detalhe.set_text("a rede só é acionada quando o movimento passa do gatilho de 2 g")
    vivo = time.time() - st["t_dado"] < 1.0
    t_conexao.set_text("● recebendo da ESP32" if vivo else "● sem dados da placa")
    t_conexao.set_color(BOM if vivo else CRITICO)

    # séries
    for m in marcas:
        m.remove()
    marcas.clear()
    if dados:
        n0 = dados[-1][0]
        t = [(d[0] - n0) / FS for d in dados]
        mags = [d[1] for d in dados]
        l_mag.set_data(t, mags)
        l_inc.set_data(t, [d[2] for d in dados])
        ax1.set_ylim(0, max(6, math.ceil(max(mags) + 0.5)))
        topo = ax1.get_ylim()[1]
        for e in evs:
            a, b = (e["n"] - PRE - n0) / FS, (e["n"] + POST - n0) / FS
            if b <= -SEG:
                continue
            cor = CRITICO if e["queda"] else BOM
            for eixo in (ax1, ax2):
                marcas.append(eixo.axvspan(a, b, color=cor, alpha=0.10, lw=0))
            marcas.append(ax1.axvline((e["n"] - n0) / FS, color=cor, lw=1.2))
            rotulo = f"QUEDA {br(100 * e['p'], 0)}%" if e["queda"] else f"normal {br(100 * e['p'], 0)}%"
            marcas.append(ax1.text(max(a, -SEG) + 0.08, topo * 0.95, rotulo, fontsize=F["marca"], va="top",
                                   color=CRITICO if e["queda"] else TEXTO_BOM, fontweight="bold"))
    else:
        l_mag.set_data([], []); l_inc.set_data([], [])

    if TESTES:
        atualiza_testes()
        return

    # lista de eventos (apresentação)
    linhas = []
    for e in reversed(evs[-6:]):
        res = "QUEDA " if e["queda"] else "normal"
        chance = f"{br(100 * e['p'], 0):>3}%"
        linhas.append(f"{e['hora'][:5]}  {res} {chance:>4}")
    t_lista.set_text("\n".join(linhas) if linhas else "(nenhum ainda)")


def atualiza_testes():
    with trava:
        atual = testes["atual"]
        linhas, ok_q, tot_q, ok_n, tot_n = [], 0, 0, 0, 0
        for i, (cod, real, nome, _) in enumerate(ROTEIRO):
            r = resultado(i)
            seta = "▶" if i == atual else " "
            marca = "  " if r is None else ("✓ " if r[0] else "✗ ")
            linhas.append(f"{seta}{marca}{cod:<4} {nome}")
            if r is not None and i in testes["feito"]:
                if real == "queda":
                    tot_q += 1; ok_q += r[0]
                else:
                    tot_n += 1; ok_n += r[0]
        n_ev = len(testes["ev"][atual])
        r_atual = resultado(atual)
    t_lista.set_text("\n".join(linhas))
    t_placar.set_text(f"quedas detectadas: {ok_q}/{tot_q}\nnormais sem alarme: {ok_n}/{tot_n}")

    cod, real, nome, instr = ROTEIRO[atual]
    t_teste.set_text(f"Teste {atual + 1}/{len(ROTEIRO)}  ·  {cod}  {nome}  "
                     f"({'QUEDA' if real == 'queda' else 'atividade normal'})")
    t_teste.set_color(CRITICO if real == "queda" else TEXTO_BOM)
    if n_ev == 0:
        fim = "Depois volte em pé, parado, e clique em Próximo (sem evento também vale)."
    else:
        fim = (f"{n_ev} evento{'s' if n_ev > 1 else ''} neste teste ({r_atual[1]}, "
               f"{'acertou' if r_atual[0] else 'errou'}). Volte em pé, parado, e clique em Próximo.")
    t_instr.set_text(f"{instr}   {fim}")


def calibrar(_=None):
    ser.write(b"c")
    with trava:
        estado["modo"], estado["msg"] = "calibrando", ""


def vai_para(i, concluir):
    with trava:
        if concluir:
            testes["feito"].add(testes["atual"])
        testes["atual"] = max(0, min(len(ROTEIRO) - 1, i))
        testes["hist"].append((estado["n"] + 1, testes["atual"]))
        estado["modo"], estado["msg"] = "espera", ""
        salva_csv()


def proximo(_=None):
    if testes["atual"] == len(ROTEIRO) - 1:
        with trava:
            testes["feito"].add(testes["atual"])
            estado["msg"] = f"Roteiro concluído. Resultados em {os.path.relpath(CSV)}"
            salva_csv()
        return
    vai_para(testes["atual"] + 1, concluir=True)


def voltar(_=None):
    vai_para(testes["atual"] - 1, concluir=False)


def refazer(_=None):
    with trava:
        testes["ev"][testes["atual"]] = []
        testes["feito"].discard(testes["atual"])
        testes["hist"].append((estado["n"] + 1, testes["atual"]))
        estado["modo"], estado["msg"] = "espera", "Teste apagado: pode refazer."
        salva_csv()


def tecla(e):
    if e.key == "c":
        calibrar()
    elif TESTES and e.key == "right":
        proximo()
    elif TESTES and e.key == "left":
        voltar()
    elif TESTES and e.key == "r":
        refazer()


b_cal = Button(fig.add_axes((0.07, 0.02, 0.22, 0.055) if TESTES else (0.07, 0.02, 0.3, 0.065)),
               "Calibrar (em pé, parado)", color="#eef3fb", hovercolor="#dde8f7")
b_cal.on_clicked(calibrar)
botoes = [b_cal]
if TESTES:
    b_vol = Button(fig.add_axes((0.34, 0.02, 0.14, 0.055)), "◀ Voltar", color="#f4f4f4", hovercolor="#e6e6e6")
    b_ref = Button(fig.add_axes((0.50, 0.02, 0.14, 0.055)), "Refazer", color="#f4f4f4", hovercolor="#e6e6e6")
    b_pro = Button(fig.add_axes((0.66, 0.02, 0.32, 0.055)), "Próximo teste ▶", color="#dde8f7",
                   hovercolor="#c9daf2")
    b_vol.on_clicked(voltar); b_ref.on_clicked(refazer); b_pro.on_clicked(proximo)
    botoes += [b_vol, b_ref, b_pro]
for b in botoes:
    b.label.set_fontsize(11 if TESTES else F["base"])
fig.canvas.mpl_connect("key_press_event", tecla)

anim = FuncAnimation(fig, atualiza, interval=60, cache_frame_data=False)
if not TESTES:
    try:
        fig.canvas.manager.window.showMaximized()   # tecla f: tela cheia (de novo f: volta)
    except Exception:
        pass
plt.show()
