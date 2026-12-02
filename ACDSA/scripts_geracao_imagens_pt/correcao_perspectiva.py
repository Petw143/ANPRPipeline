"""
Fluxograma do procedimento de correção condicional de perspectiva (em português).
"""

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.pyplot as plt

# Configura fonte sans-serif com fallbacks compatíveis com Linux
plt.rcParams["font.sans-serif"] = [
    "Segoe UI",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
    "sans-serif",
]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300

# Dimensões calibradas para coluna simples em padrão acadêmico
fig, ax = plt.subplots(figsize=(7.2, 10.8), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
ax.set_xlim(0, 10)
ax.set_ylim(0, 16.5)
ax.axis("off")

# Paleta acadêmica unificada consistente com o diagrama de funil
COR_ARDOSIA_ESCURA = "#0F172A"  # Texto principal e bordas de destaque
COR_AZUL_MARINHO = "#1C3D60"    # Ações de transformação
COR_AZUL_ACO = "#206894"        # Nós de decisão e caminhos ativos
COR_FUNDO_CARTAO = "#F8FAFC"    # Fundo neutro dos contêineres
COR_BORDA_CARTAO = "#CBD5E1"    # Borda sutil
COR_DESVIO = "#475569"          # Ardósia suave para retornos conservadores
COR_TEXTO_PRINCIPAL = "#1E293B" # Texto padrão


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
    title_fs=8.4,
    sub_fs=7.0,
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
            x, y + h * 0.16, titulo,
            ha="center", va="center", color=text_color,
            fontsize=title_fs, fontweight="bold", zorder=4,
        )
        ax.text(
            x, y - h * 0.20, subtitulo,
            ha="center", va="center", color="#64748B",
            fontsize=sub_fs, zorder=4,
        )
    else:
        ax.text(
            x, y, titulo,
            ha="center", va="center", color=text_color,
            fontsize=title_fs, fontweight="bold", zorder=4,
        )


def desenhar_losango(x, y, w, h, texto, bg_color="#FFFFFF", border_color=COR_AZUL_ACO, fs=7.5):
    """Desenha um nó clássico de decisão em forma de losango."""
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
        linewidth=1.3,
        zorder=4,
    )
    ax.add_patch(losango)
    ax.text(
        x, y, texto,
        ha="center", va="center", color=COR_ARDOSIA_ESCURA,
        fontsize=fs, fontweight="bold", zorder=5,
    )


def desenhar_seta(inicio, fim, texto=None, pos_texto=None, cor_texto="#0F172A", cor="#334155", lw=1.2, estilo="-|>"):
    """Desenha uma seta direcional limpa com rótulo de decisão opcional."""
    ax.annotate(
        "",
        xy=fim,
        xytext=inicio,
        arrowprops=dict(arrowstyle=estilo, color=cor, lw=lw, mutation_scale=10),
        zorder=3,
    )
    if texto and pos_texto:
        ax.text(
            pos_texto[0], pos_texto[1], texto,
            ha="center", va="center", color=cor_texto,
            fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="#ffffff", edgecolor="none"),
            zorder=5,
        )


# Contêiner de fundo da Fase 1
caixa_f1 = FancyBboxPatch(
    (0.4, 8.8), 9.2, 5.8,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC", edgecolor="#94A3B8", linestyle="--", linewidth=1.0, zorder=1,
)
ax.add_patch(caixa_f1)
ax.text(
    0.65, 14.15,
    "FASE 1: ESTIMATIVA DE INCLINAÇÃO\nE SAÍDA ANTECIPADA",
    color="#334155", fontsize=7.5, fontweight="bold", va="center", linespacing=1.25, zorder=2,
)

# Contêiner de fundo da Fase 2
caixa_f2 = FancyBboxPatch(
    (0.4, 1.8), 9.2, 6.7,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC", edgecolor="#94A3B8", linestyle="--", linewidth=1.0, zorder=1,
)
ax.add_patch(caixa_f2)
ax.text(
    0.65, 8.05,
    "FASE 2: RETIFICAÇÃO GEOMÉTRICA\nEM CAMADAS (HOMOGRAFIA)",
    color="#334155", fontsize=7.5, fontweight="bold", va="center", linespacing=1.25, zorder=2,
)

# Nó de entrada
desenhar_cartao(
    4.2, 15.6, 4.9, 0.68,
    "Recorte Validado da Placa",
    "Limites numéricos e área positiva verificados",
    bg_color="#FFFFFF", border_color="#0F172A",
)

# Pré-processamento: bordas e linhas
desenhar_cartao(
    4.2, 13.3, 4.9, 0.85,
    "Estimativa de Orientação de Linhas",
    "Escala de Cinza → Canny → HoughLinesP",
    bg_color="#FFFFFF",
)
desenhar_seta((4.2, 15.25), (4.2, 13.75))

# Decisão 1: verificação de ângulo
desenhar_losango(4.2, 11.5, 3.4, 1.2, "Ângulo Médio\nθ ≤ 3° ?")
desenhar_seta((4.2, 12.85), (4.2, 12.1))

# Desvio de saída antecipada (placa alinhada)
desenhar_cartao(
    8.25, 11.5, 2.45, 0.75,
    "Ignorar Transformação",
    "Placa já alinhada",
    bg_color="#F1F5F9", border_color=COR_DESVIO, title_fs=8.1,
)
desenhar_seta((5.9, 11.5), (7.02, 11.5), texto="SIM", pos_texto=(6.45, 11.72))

# Linha pontilhada da saída antecipada até a saída final
ax.plot([8.25, 8.25], [11.1, 0.8], color=COR_DESVIO, lw=1.2, linestyle=":", zorder=2)
desenhar_seta((8.25, 0.8), (6.3, 0.8), cor=COR_DESVIO)

# Avanço para a Fase 2
desenhar_seta((4.2, 10.9), (4.2, 9.65), texto="NÃO\n(θ > 3°)", pos_texto=(3.68, 10.25))

# Entrada da Fase 2: processamento de contornos
desenhar_cartao(
    4.2, 9.2, 5.0, 0.85,
    "Aproximação de Contornos",
    "Limiar Adaptativo → Morfologia → Contornos",
    bg_color="#FFFFFF",
)

# Decisão 2: polígono de 4 vértices
desenhar_losango(4.2, 7.3, 3.8, 1.25, "Polígono de 4\nVértices Detectado?", fs=7.0)
desenhar_seta((4.2, 8.75), (4.2, 7.93))

# Caminho A: transformação completa de perspectiva (homografia)
desenhar_cartao(
    1.8, 5.7, 2.5, 0.80,
    "Homografia Completa",
    "warpPerspective()",
    bg_color="#F0F7FF", border_color=COR_AZUL_MARINHO, title_fs=8.1,
)
# Roteamento ortogonal: esquerda e para baixo
ax.plot([2.3, 1.8], [7.3, 7.3], color="#334155", lw=1.2, zorder=2)
desenhar_seta((1.8, 7.3), (1.8, 6.1), texto="SIM", pos_texto=(2.1, 7.5))

# Decisão 3: fallback para minAreaRect
desenhar_losango(5.2, 5.7, 3.2, 1.2, "minAreaRect\nVálido?")
desenhar_seta((4.2, 6.67), (5.2, 6.3), texto="NÃO", pos_texto=(4.85, 6.62))

# Caminho B: rotação via minAreaRect
desenhar_cartao(
    4.0, 4.1, 2.45, 0.75,
    "Rotação Delimitadora",
    "Transformação minAreaRect",
    bg_color="#F8FAFC", border_color=COR_AZUL_ACO, title_fs=8.0,
)
desenhar_seta((4.3, 5.1), (4.0, 4.5), texto="SIM", pos_texto=(3.9, 4.9))

# Caminho C: retorno conservador (manter original)
desenhar_cartao(
    6.75, 4.1, 2.55, 0.75,
    "Manter Original",
    "Nenhum contorno encontrado",
    bg_color="#F1F5F9", border_color=COR_DESVIO, title_fs=8.0,
)
desenhar_seta((6.1, 5.1), (6.75, 4.5), texto="NÃO", pos_texto=(6.65, 4.9))

# Nó de saída
desenhar_cartao(
    4.2, 0.8, 4.2, 0.75,
    "Saída da Placa Retificada",
    "Pronta para Melhoria e Classificação",
    bg_color="#0F172A", border_color="#0F172A", text_color="#FFFFFF",
)

# Rotas até a saída
# Da Homografia Completa
ax.plot([1.8, 1.8, 3.2], [5.3, 1.9, 1.9], color=COR_AZUL_MARINHO, lw=1.2, zorder=2)
desenhar_seta((3.2, 1.9), (3.6, 1.2), cor=COR_AZUL_MARINHO)

# Do minAreaRect
ax.plot([4.0, 4.0], [3.7, 1.2], color="#334155", lw=1.1, zorder=2)

# Do retorno conservador
ax.plot([6.75, 6.75, 4.8], [3.7, 1.9, 1.9], color=COR_DESVIO, lw=1.1, zorder=2)
desenhar_seta((4.8, 1.9), (4.4, 1.2), cor=COR_DESVIO)

# Faixa explicativa do comportamento conservador
faixa_aviso = FancyBboxPatch(
    (0.6, 2.02), 8.8, 0.44,
    boxstyle="round,pad=0.01,rounding_size=0.04",
    facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.8, zorder=2,
)
ax.add_patch(faixa_aviso)
ax.text(
    5.0, 2.24,
    "Filosofia Conservadora: A correção de perspectiva é condicional; recortes mal definidos seguem inalterados para evitar distorções.",
    ha="center", va="center", color="#1E40AF", fontsize=6.4, fontstyle="italic", zorder=3,
)

plt.tight_layout()

plt.savefig("fluxograma_correcao_perspectiva_pt.png", format="png", bbox_inches="tight", dpi=300)
plt.savefig("fluxograma_correcao_perspectiva_pt.pdf", format="pdf", bbox_inches="tight", dpi=300)
plt.close(fig)

print("Fluxograma gerado com sucesso:")
print(" - Imagem matricial (raster): fluxograma_correcao_perspectiva_pt.png (300 DPI)")
print(" - Gráfico vetorial: fluxograma_correcao_perspectiva_pt.pdf")
