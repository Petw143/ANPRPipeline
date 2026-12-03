"""
Gera o diagrama de funil com os resultados acumulados por etapa do pipeline (em português).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.pyplot as plt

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


def fmt_pt(valor, casas=1):
    """Formata um número decimal utilizando vírgula como separador."""
    return f"{valor:.{casas}f}".replace(".", ",")


etapas = [
    {
        "nome": "Imagens de Entrada",
        "contagem": 172,
        "pct_total": 100.0,
        "detalhe": "Conjunto independente hold-out de avaliação",
    },
    {
        "nome": "Detecção de Veículo e Placa",
        "contagem": 171,
        "pct_total": 99.4,
        "detalhe": "Detecções válidas veículo–placa",
    },
    {
        "nome": "Classificação do Padrão de Placa",
        "contagem": 164,
        "pct_total": 95.3,
        "detalhe": "95,9% das 171 detectadas",
    },
    {
        "nome": "Validação Sintática por Regex",
        "contagem": 116,
        "pct_total": 67.4,
        "detalhe": "116 de 171 detectadas",
    },
    {
        "nome": "Sucesso Estrito Ponta a Ponta",
        "contagem": 110,
        "pct_total": 64.0,
        "detalhe": "110/116 aprovadas (94,8% pós-Regex)",
    },
]

fig, ax = plt.subplots(figsize=(9.2, 6.0), facecolor="#ffffff")
ax.set_facecolor("#ffffff")

cores_niveis = ["#0F172A", "#19283E", "#1C3D60", "#1B5279", "#206894"]

altura_nivel = 0.35
espaco = 0.04
total_etapas = len(etapas)

larguras_trapezios = [
    (8.8, 8.3),
    (8.1, 7.5),
    (7.3, 6.6),
    (6.4, 5.6),
    (5.4, 4.6),
]

posicoes_y = []
desloc_x = -1.1

for i, etapa in enumerate(etapas):
    w_topo, w_base = larguras_trapezios[i]

    y_base = (total_etapas - 1 - i) * (altura_nivel + espaco)
    y_topo = y_base + altura_nivel

    posicoes_y.append((y_base, y_topo, (w_topo + w_base) / 2.0))

    pontos_poly = [
        [-w_topo / 2.0 + desloc_x, y_topo],
        [w_topo / 2.0 + desloc_x, y_topo],
        [w_base / 2.0 + desloc_x, y_base],
        [-w_base / 2.0 + desloc_x, y_base],
    ]

    poligono_nivel = Polygon(
        pontos_poly,
        closed=True,
        facecolor=cores_niveis[i],
        edgecolor="#0F172A",
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(poligono_nivel)

    ax.plot(
        [-w_topo / 2.0 + 0.05 + desloc_x, w_topo / 2.0 - 0.05 + desloc_x],
        [y_topo - 0.02, y_topo - 0.02],
        color="#FFFFFF", alpha=0.20, linewidth=1.0, zorder=4,
    )

    pct_str = fmt_pt(etapa["pct_total"], 1)
    if i == 0 or i == 4:
        ax.text(
            desloc_x, y_base + altura_nivel * 0.64, etapa["nome"],
            ha="center", va="center", color="#FFFFFF",
            fontsize=13.5 if i == 4 else 14.8, fontweight="bold", zorder=5,
        )
        ax.text(
            desloc_x, y_base + altura_nivel * 0.28,
            f"N = {etapa['contagem']} ({pct_str}%)\n{etapa['detalhe']}",
            ha="center", va="center",
            color="#E2E8F0" if i == 0 else "#F8FAFC",
            fontsize=11.4 if i == 4 else 12.0, linespacing=1.15, zorder=5,
        )
    else:
        fs_titulo = 13.6 if i in (2, 3) else 14.0
        fs_sub = 11.4 if i == 3 else (11.8 if i == 2 else 12.0)
        ax.text(
            desloc_x, y_base + altura_nivel * 0.64, etapa["nome"],
            ha="center", va="center", color="#FFFFFF",
            fontsize=fs_titulo, fontweight="bold", zorder=5,
        )
        ax.text(
            desloc_x, y_base + altura_nivel * 0.28,
            f"N = {etapa['contagem']} ({pct_str}%)  —  {etapa['detalhe']}",
            ha="center", va="center", color="#E2E8F0",
            fontsize=fs_sub, linespacing=1.10, zorder=5,
        )

itens_perda = [
    {"etapa": 1, "texto": "-1 Detecção perdida\n(0,6%)"},
    {"etapa": 2, "texto": "-7 Erros de classificação\n(4,1%)"},
    {"etapa": 3, "texto": "-55 Rejeições sintáticas\n(sobre 171 detectadas)"},
    {"etapa": 4, "texto": "-6 Leituras erradas\naprovadas pelo Regex"},
]

largura_caixa = 4.25
altura_caixa = 0.31
x_inicio_caixa = 3.55

for item in itens_perda:
    i = item["etapa"]
    y_base_anterior = posicoes_y[i - 1][0]
    y_topo_atual = posicoes_y[i][1]
    y_meio = (y_base_anterior + y_topo_atual) / 2.0

    w_base_anterior = larguras_trapezios[i - 1][1]
    x_inicio_seta = (w_base_anterior / 2.0) + 0.15 + desloc_x

    ax.annotate(
        "",
        xy=(x_inicio_caixa, y_meio),
        xytext=(x_inicio_seta, y_meio),
        arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.1, mutation_scale=9),
        zorder=2,
    )

    caixa_perda = FancyBboxPatch(
        (x_inicio_caixa, y_meio - (altura_caixa / 2.0)),
        largura_caixa,
        altura_caixa,
        boxstyle="round,pad=0.01,rounding_size=0.05",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=4,
    )
    ax.add_patch(caixa_perda)

    ax.text(
        x_inicio_caixa + (largura_caixa / 2.0), y_meio, item["texto"],
        ha="center", va="center", color="#334155",
        fontsize=12.2, fontweight="bold", linespacing=1.12, zorder=5,
    )

ax.set_xlim(-5.62, 7.92)
ax.set_ylim(-0.06, total_etapas * (altura_nivel + espaco) + 0.04)
ax.axis("off")

parser = argparse.ArgumentParser(
    description="Gera a figura de funil de resultados do pipeline ANPR em PNG e PDF."
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("."),
    help="Diretório de saída para os arquivos gerados (padrão: diretório atual).",
)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

caminho_png = args.output_dir / "funil_resultados_pipeline_pt.png"
caminho_pdf = args.output_dir / "funil_resultados_pipeline_pt.pdf"

plt.tight_layout()
plt.savefig(caminho_png, format="png", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
plt.savefig(caminho_pdf, format="pdf", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

print(f"Gerado: {caminho_png} e {caminho_pdf}")
