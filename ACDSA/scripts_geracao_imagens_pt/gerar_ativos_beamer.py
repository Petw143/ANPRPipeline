"""
Gera os ativos visuais complementares para a apresentação Beamer do TCC02:
  1. mosaico_desafios_reais.{pdf,png} — 3 cenas reais do Dataset/Test/ (S02)
  2. caso_peugeot_comparativo.{pdf,png} — 34.jpg ilustrando PEUGEOT->PEU6E07 vs. KXD1174 (S12)
  3. jetson_orin_nano_clean.png e raspberry_pi_5_clean.png — recortes sem margens mortas (S07/S13)
"""

from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "sans-serif"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

RAIZ = Path(__file__).resolve().parents[2]
DATASET_DIR = RAIZ / "Dataset" / "Test"
GALLERY_DIR = RAIZ / "TCC02" / "ECO_beamer" / "gallery"

AZUL_UNIFEI = "#003A70"
VERDE_OK = "#15803D"
VERMELHO_ERR = "#B91C1C"


def carregar_rgb(caminho: Path) -> np.ndarray:
    img = cv2.imread(str(caminho))
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def gerar_mosaico_desafios() -> None:
    paineis = [
        ("70.jpg", "Ângulo Oblíquo (RENAVAM)", "Perspectiva acentuada"),
        ("10.jpg", "Sombras e Perspectiva (Mercosul)", "Iluminação irregular"),
        ("121.jpg", "Múltiplos Veículos e Textos", "Letreiros e baixa escala"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.45), facecolor="#FFFFFF")
    for ax, (arq, titulo, sub) in zip(axes, paineis):
        img = carregar_rgb(DATASET_DIR / arq)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.2)
        ax.set_title(titulo, fontsize=10.0, fontweight="bold", color=AZUL_UNIFEI, pad=6)
        ax.set_xlabel(sub, fontsize=8.8, color="#475569", labelpad=4)

    plt.tight_layout(w_pad=0.9)
    for ext in ("png", "pdf"):
        out = GALLERY_DIR / f"mosaico_desafios_reais.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="#FFFFFF")
    plt.close(fig)


def gerar_caso_peugeot() -> None:
    img = carregar_rgb(DATASET_DIR / "34.jpg")  # 640x640

    fig, ax = plt.subplots(figsize=(5.4, 4.7), facecolor="#FFFFFF")
    ax.imshow(img)
    ax.set_xlim(0, 640)
    ax.set_ylim(545, 55)  # corta faixa inferior vazia do para-choque para foco melhor
    ax.axis("off")

    # Caixa vermelha no emblema PEUGEOT (medido em 640x640: x=122..262, y=268..330)
    rect_err = Rectangle(
        (120, 266), 146, 66,
        linewidth=2.6, edgecolor=VERMELHO_ERR, facecolor="none", zorder=4,
    )
    ax.add_patch(rect_err)
    ax.text(
        193, 252,
        "Zero-Shot (Full)\n\"PEUGEOT\" → PEU6E07",
        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=VERMELHO_ERR, edgecolor="none", alpha=0.95),
        zorder=5,
    )

    # Caixa verde na placa real KXD-1174 (x=344..540, y=190..384)
    rect_ok = Rectangle(
        (344, 188), 196, 198,
        linewidth=2.8, edgecolor=VERDE_OK, facecolor="none", zorder=4,
    )
    ax.add_patch(rect_ok)
    ax.text(
        442, 404,
        "Nosso Detector + Fine-Tuned (Crop)\nKXD1174  (conf. 0,98)",
        ha="center", va="top", fontsize=8.6, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=VERDE_OK, edgecolor="none", alpha=0.95),
        zorder=5,
    )

    for ext in ("png", "pdf"):
        out = GALLERY_DIR / f"caso_peugeot_comparativo.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="#FFFFFF")
    plt.close(fig)


def otimizar_fotos_hardware() -> None:
    pares = [
        ("jetsonorin-nano-super-dev-kit-1920_1080h.png", "jetson_orin_nano_clean.png", 900),
        ("PI_5_HERO.png", "raspberry_pi_5_clean.png", 900),
    ]
    for orig, dest, max_w in pares:
        p_orig = GALLERY_DIR / orig
        if not p_orig.exists():
            continue
        im = Image.open(p_orig).convert("RGBA")
        arr = np.array(im)
        # Detecta conteúdo não-branco e não-transparente
        mask = (arr[:, :, 3] > 20) & ~((arr[:, :, 0] > 248) & (arr[:, :, 1] > 248) & (arr[:, :, 2] > 248))
        ys, xs = np.where(mask)
        if len(xs) > 0:
            pad = 24
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(arr.shape[1], int(xs.max()) + pad)
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(arr.shape[0], int(ys.max()) + pad)
            im = im.crop((x0, y0, x1, y1))
        if im.width > max_w:
            nova_h = int(round(im.height * (max_w / im.width)))
            im = im.resize((max_w, nova_h), Image.Resampling.LANCZOS)
        # Compõe sobre branco para PDF limpo e leve
        fundo = Image.new("RGB", im.size, (255, 255, 255))
        fundo.paste(im, mask=im.split()[3])
        fundo.save(GALLERY_DIR / dest, format="PNG", optimize=True)


if __name__ == "__main__":
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    gerar_mosaico_desafios()
    gerar_caso_peugeot()
    otimizar_fotos_hardware()
    print("Ativos Beamer gerados com sucesso em:", GALLERY_DIR)
