"""
Gera o diagrama de funil com os resultados acumulados por etapa do pipeline (em português).
"""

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


def fmt_pt(valor, casas=1):
    """Formata um número decimal utilizando vírgula como separador."""
    return f"{valor:.{casas}f}".replace(".", ",")


etapas = [
    {
        "nome": "Imagens de Entrada",
        "contagem": 172,
        "pct_total": 100.0,
        "detalhe": "Conjunto independente de avaliação ponta a ponta",
    },
    {
        "nome": "Detecção de Veículo e Placa",
        "contagem": 167,
        "pct_total": 97.1,
        "detalhe": "Detecções válidas veículo–placa",
    },
    {
        "nome": "Classificação do Padrão de Placa",
        "contagem": 161,
        "pct_total": 93.6,
        "detalhe": "96,4% acurácia condicional",
    },
    {
        "nome": "Validação Sintática por Regex",
        "contagem": 130,
        "pct_total": 75.6,
        "detalhe": "77,8% conformidade\n(incl. 11 placas recuperadas)",
    },
    {
        "nome": "Sucesso Estrito Ponta a Ponta",
        "contagem": 115,
        "pct_total": 66.9,
        "detalhe": "Critério de acerto exato",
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
            fontsize=13.0 if i == 4 else 13.8, fontweight="bold", zorder=5,
        )
        ax.text(
            desloc_x, y_base + altura_nivel * 0.28,
            f"N = {etapa['contagem']} ({pct_str}%)\n{etapa['detalhe']}",
            ha="center", va="center",
            color="#E2E8F0" if i == 0 else "#F8FAFC",
            fontsize=11.0, linespacing=1.15, zorder=5,
        )
    else:
        fs_titulo = 12.6 if i == 2 else 13.0
        fs_sub = 10.6 if i == 3 else 11.2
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
    {"etapa": 1, "texto": "-5 Detecções perdidas\n(2,9%)"},
    {"etapa": 2, "texto": "-6 Erros de classificação\n(3,6%)"},
    {"etapa": 3, "texto": "-37 Erros sintáticos\nirrecuperáveis"},
    {"etapa": 4, "texto": "-15 Erros de reconhecimento\nde caracteres"},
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
        fontsize=11.0, fontweight="bold", linespacing=1.08, zorder=5,
    )

ax.set_xlim(-6.0, 8.2)
ax.set_ylim(-0.2, total_etapas * (altura_nivel + espaco) + 0.2)
ax.axis("off")

plt.tight_layout()
plt.savefig("funil_resultados_pipeline_pt.png", format="png", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight")
plt.savefig("funil_resultados_pipeline_pt.pdf", format="pdf", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight")
plt.close(fig)

print("Gerado: funil_resultados_pipeline_pt.png e funil_resultados_pipeline_pt.pdf")
