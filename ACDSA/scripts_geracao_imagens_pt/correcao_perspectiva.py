"""
Fluxograma do procedimento de correção condicional de perspectiva (em português).
Reflete fielmente a lógica de `Functions/corrigir_perspectiva.py`.
"""

import argparse
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.pyplot as plt

# Configura fonte sans-serif e incorporação vetorial (Type 42)
plt.rcParams["font.sans-serif"] = [
    "Segoe UI",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
    "sans-serif",
]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# Dimensões calibradas para coluna simples em padrão acadêmico
fig, ax = plt.subplots(figsize=(7.6, 11.4), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
ax.set_xlim(0, 10.2)
ax.set_ylim(0, 17.5)
ax.axis("off")

# Paleta acadêmica unificada
COR_ARDOSIA_ESCURA = "#0F172A"
COR_AZUL_MARINHO = "#1C3D60"
COR_AZUL_ACO = "#206894"
COR_DESVIO = "#475569"
COR_TEXTO_PRINCIPAL = "#1E293B"


def desenhar_cartao(
    x,
    y,
    w,
    h,
    titulo,
    subtitulo=None,
    bg_color="#FFFFFF",
    border_color=COR_ARDOSIA_ESCURA,
    lw=1.2,
    text_color=COR_TEXTO_PRINCIPAL,
    sub_color="#64748B",
    title_fs=8.5,
    sub_fs=7.1,
):
    """Desenha um cartão arredondado com título e subtítulo opcional."""
    cartao = FancyBboxPatch(
        (x - w / 2.0, y - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(cartao)

    if subtitulo:
        ax.text(
            x,
            y + h * 0.18,
            titulo,
            ha="center",
            va="center",
            color=text_color,
            fontsize=title_fs,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            x,
            y - h * 0.19,
            subtitulo,
            ha="center",
            va="center",
            color=sub_color,
            fontsize=sub_fs,
            zorder=4,
        )
    else:
        ax.text(
            x,
            y,
            titulo,
            ha="center",
            va="center",
            color=text_color,
            fontsize=title_fs,
            fontweight="bold",
            zorder=4,
        )


def desenhar_losango(x, y, w, h, texto, bg_color="#FFFFFF", border_color=COR_AZUL_ACO, fs=7.5):
    """Desenha um nó de decisão em forma de losango com margem confortável para o texto."""
    losango = Polygon(
        [
            [x, y + h / 2.0],
            [x + w / 2.0, y],
            [x, y - h / 2.0],
            [x - w / 2.0, y],
        ],
        closed=True,
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.35,
        zorder=4,
    )
    ax.add_patch(losango)
    ax.text(
        x,
        y,
        texto,
        ha="center",
        va="center",
        color=COR_ARDOSIA_ESCURA,
        fontsize=fs,
        fontweight="bold",
        linespacing=1.18,
        zorder=5,
    )


def desenhar_seta(inicio, fim, texto=None, pos_texto=None, cor_texto="#0F172A", cor="#334155", lw=1.2, estilo="-|>"):
    """Desenha uma seta direcional limpa com rótulo opcional."""
    ax.annotate(
        "",
        xy=fim,
        xytext=inicio,
        arrowprops=dict(arrowstyle=estilo, color=cor, lw=lw, mutation_scale=10),
        zorder=3,
    )
    if texto and pos_texto:
        ax.text(
            pos_texto[0],
            pos_texto[1],
            texto,
            ha="center",
            va="center",
            color=cor_texto,
            fontsize=7.3,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#ffffff", edgecolor="none"),
            zorder=6,
        )


# Contêiner Fase 1
caixa_f1 = FancyBboxPatch(
    (0.35, 10.45),
    9.5,
    5.15,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC",
    edgecolor="#94A3B8",
    linestyle="--",
    linewidth=1.0,
    zorder=1,
)
ax.add_patch(caixa_f1)
ax.text(
    0.6,
    15.15,
    "FASE 1: ESTIMATIVA DE INCLINAÇÃO\nE SAÍDA ANTECIPADA",
    color="#334155",
    fontsize=7.6,
    fontweight="bold",
    va="center",
    linespacing=1.22,
    zorder=2,
)

# Contêiner Fase 2
caixa_f2 = FancyBboxPatch(
    (0.35, 2.55),
    9.5,
    7.60,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC",
    edgecolor="#94A3B8",
    linestyle="--",
    linewidth=1.0,
    zorder=1,
)
ax.add_patch(caixa_f2)
ax.text(
    0.6,
    9.72,
    "FASE 2: VALIDAÇÃO DE CONTORNO\nE RETIFICAÇÃO GEOMÉTRICA",
    color="#334155",
    fontsize=7.6,
    fontweight="bold",
    va="center",
    linespacing=1.22,
    zorder=2,
)

# Entrada
desenhar_cartao(
    4.1,
    16.65,
    5.2,
    0.72,
    "Recorte Validado da Placa",
    "Limites numéricos e área positiva verificados",
    bg_color="#FFFFFF",
    border_color="#0F172A",
)

# Fase 1: Estimativa
desenhar_cartao(
    4.1,
    14.20,
    5.0,
    0.84,
    "Estimativa de Orientação de Linhas",
    "Escala de Cinza → Canny → HoughLinesP",
    bg_color="#FFFFFF",
)
desenhar_seta((4.1, 16.28), (4.1, 14.64))

# Decisão 1
desenhar_losango(4.1, 12.25, 4.3, 1.50, "Ângulo Médio |θ| ≤ 3°\nou sem linhas?", fs=7.5)
desenhar_seta((4.1, 13.77), (4.1, 13.01))

# Saída antecipada Fase 1
desenhar_cartao(
    8.35,
    12.25,
    2.55,
    0.84,
    "Ignorar Transformação",
    "Placa suficientemente alinhada",
    bg_color="#F1F5F9",
    border_color=COR_DESVIO,
    title_fs=8.1,
)
desenhar_seta((6.26, 12.25), (7.06, 12.25), texto="SIM", pos_texto=(6.65, 12.50))

# Retorno pontilhado da Fase 1 até a saída final
ax.plot([8.95, 9.55, 9.55], [11.82, 11.82, 0.72], color=COR_DESVIO, lw=1.2, linestyle=":", zorder=2)
desenhar_seta((9.55, 0.72), (6.55, 0.72), cor=COR_DESVIO)

# Seta Fase 1 -> Fase 2
desenhar_seta((4.1, 11.49), (4.1, 9.16), texto="NÃO (|θ| > 3°)", pos_texto=(3.35, 10.82))

# Fase 2: Extração de contornos
desenhar_cartao(
    4.1,
    8.70,
    5.2,
    0.86,
    "Extração e Limpeza de Contornos",
    "Bordas Canny ≥ 0,5% → Limiar Adaptativo → Morfologia",
    bg_color="#FFFFFF",
)

# Decisão 2: Contorno válido (5% a 99,7%)
desenhar_losango(4.1, 6.75, 4.3, 1.50, "Contorno Válido?\n(Área 5% a 99,7%)", fs=7.5)
desenhar_seta((4.1, 8.26), (4.1, 7.51))

# Ramo NÃO da Decisão 2 -> Manter Original
desenhar_cartao(
    8.05,
    6.75,
    2.85,
    0.92,
    "Manter Original",
    "Poucas bordas ou\nárea fora de [5%; 99,7%]",
    bg_color="#F1F5F9",
    border_color=COR_DESVIO,
    title_fs=8.1,
    sub_fs=6.8,
)
desenhar_seta((6.26, 6.75), (6.61, 6.75))
ax.text(
    6.42,
    7.02,
    "NÃO",
    ha="center",
    va="center",
    color=COR_ARDOSIA_ESCURA,
    fontsize=7.3,
    fontweight="bold",
    zorder=6,
)

# Retorno do ramo NÃO contornando por fora da faixa explicativa até a saída final
ax.plot([8.85, 9.15, 9.15, 6.20], [6.28, 6.28, 1.32, 1.32], color=COR_DESVIO, lw=1.15, zorder=2)
desenhar_seta((6.20, 1.32), (5.55, 1.12), cor=COR_DESVIO)

# Decisão 3: Polígono de 4 vértices?
desenhar_losango(4.1, 4.75, 4.2, 1.40, "Polígono de 4 Vértices?\n(approxPolyDP)", fs=7.3)
desenhar_seta((4.1, 5.99), (4.1, 5.46), texto="SIM", pos_texto=(3.78, 5.74))

# Ramo SIM da Decisão 3 -> Homografia Completa
desenhar_cartao(
    2.1,
    3.18,
    2.95,
    0.84,
    "Homografia Completa",
    "warpPerspective (4 vértices)",
    bg_color="#EFF6FF",
    border_color=COR_AZUL_MARINHO,
    title_fs=8.1,
)
ax.plot([2.0, 2.1], [4.75, 4.75], color="#334155", lw=1.2, zorder=2)
desenhar_seta((2.1, 4.75), (2.1, 3.62), texto="SIM", pos_texto=(1.75, 4.32))

# Ramo NÃO da Decisão 3 -> Homografia via minAreaRect
desenhar_cartao(
    5.65,
    3.18,
    3.15,
    0.84,
    "Homografia via minAreaRect",
    "Retângulo rotacionado mínimo",
    bg_color="#F8FAFC",
    border_color=COR_AZUL_ACO,
    title_fs=8.0,
)
ax.plot([6.20, 6.45, 6.45, 5.65], [4.75, 4.75, 3.85, 3.85], color="#334155", lw=1.2, zorder=2)
desenhar_seta((5.65, 3.85), (5.65, 3.62), texto="NÃO", pos_texto=(6.78, 4.30))

# Nó de saída
desenhar_cartao(
    4.1,
    0.72,
    4.8,
    0.78,
    "Placa Retificada (Saída)",
    "Pronta para melhoria condicional e classificação",
    bg_color="#0F172A",
    border_color="#0F172A",
    text_color="#FFFFFF",
    sub_color="#CBD5E1",
)

# Conexões para o nó de saída contornando lateralmente a faixa explicativa
ax.plot([1.25, 0.60, 0.60, 2.65], [2.75, 2.75, 1.32, 1.32], color=COR_AZUL_MARINHO, lw=1.2, zorder=2)
desenhar_seta((2.65, 1.32), (3.15, 1.12), cor=COR_AZUL_MARINHO)

ax.plot([5.65, 5.65, 4.35], [2.75, 2.38, 2.38], color=COR_AZUL_ACO, lw=1.2, zorder=2)
ax.plot([4.35, 4.35], [2.38, 1.50], color=COR_AZUL_ACO, lw=1.2, zorder=2)
desenhar_seta((4.35, 1.50), (4.15, 1.12), cor=COR_AZUL_ACO)

# Faixa explicativa posicionada abaixo da Fase 2, livre de linhas verticais
faixa_aviso = FancyBboxPatch(
    (0.85, 1.72),
    7.9,
    0.42,
    boxstyle="round,pad=0.01,rounding_size=0.04",
    facecolor="#EFF6FF",
    edgecolor="#93C5FD",
    linewidth=0.85,
    zorder=5,
)
ax.add_patch(faixa_aviso)
ax.text(
    4.80,
    1.93,
    "Filosofia conservadora: recortes já alinhados ou sem contorno válido seguem inalterados para evitar distorções.",
    ha="center",
    va="center",
    color="#1E40AF",
    fontsize=6.4,
    fontstyle="italic",
    zorder=6,
)


def main():
    parser = argparse.ArgumentParser(
        description="Gera a figura de fluxograma de correção condicional de perspectiva em PNG e PDF."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("TCC02/ECO_artigo_TCC02/imagens_pt"),
        help="Diretório de saída dos arquivos gerados.",
    )
    parser.add_argument(
        "--mirror-dirs",
        nargs="*",
        default=["TCC02/imagens_pt", "ACDSA/imagens_pt"],
        help="Diretórios adicionais para espelhar PNG e PDF.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    caminho_png = args.output_dir / "fluxograma_correcao_perspectiva_pt.png"
    caminho_pdf = args.output_dir / "fluxograma_correcao_perspectiva_pt.pdf"

    plt.tight_layout()
    plt.savefig(caminho_png, format="png", bbox_inches="tight", dpi=300)
    plt.savefig(caminho_pdf, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Gerado: {caminho_png} e {caminho_pdf}")

    for mirror in args.mirror_dirs:
        if not mirror:
            continue
        dest_dir = Path(mirror)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in (caminho_png, caminho_pdf):
            dst = dest_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
                print(f"Espelhado: {dst}")


if __name__ == "__main__":
    main()
