"""
Exemplo ilustrativo de correção posicional e validação por Regex (em português),
resolvendo ambiguidades comuns de OCR antes da validação sintática.
"""

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt

# ---- Fontes acadêmicas (com fallbacks para Linux) ----
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Times",
    "DejaVu Serif",
]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.monospace"] = [
    "Courier New",
    "Liberation Mono",
    "DejaVu Sans Mono",
    "monospace",
]

# ---- Paleta acadêmica unificada ----
TINTA = "#0F172A"
ACO = "#2C4A63"
CARTAO_FUNDO = "#F8FAFC"
CARTAO_BORDA = "#CBD5E1"
TEXTO_SUB = "#64748B"
ERRO_FUNDO = "#F5EBEB"
ERRO_BORDA = "#9B2C2C"
SUCESSO_FUNDO = "#EDF1F5"
SUCESSO_BORDA = "#1C3D60"

# ---- Dados do exemplo ----
PLACA_FINAL = ["F", "J", "B", "4", "E", "1", "2"]
MASCARA = ["L", "L", "L", "N", "L", "N", "N"]
INDICE_ERRO = 5
CARACTERE_BRUTO = "I"

ORDEM_BRUTA = [
    ("2", 0.97),
    ("F", 0.95),
    ("4", 0.93),
    ("J", 0.91),
    ("I", 0.88),
    ("E", 0.85),
    ("B", 0.82),
]

REORDENADA = ["F", "J", "B", "4", "E", "I", "2"]
REGEX = r"^[A-Z]{3}\d[A-Z]\d{2}$"
N = 7

# ---- Proporções horizontais ----
LARGURA_BLOCO = 0.34
ESPACO = 0.045
PASSO = LARGURA_BLOCO + ESPACO
LARGURA_LINHA = N * LARGURA_BLOCO + (N - 1) * ESPACO


def fmt_pt(valor, casas=2):
    """Formata um número decimal utilizando vírgula como separador."""
    return f"{valor:.{casas}f}".replace(".", ",")


# ============================================================
# FIGURA
# ============================================================

fig, ax = plt.subplots(figsize=(7.16, 6.10), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
ax.set_xlim(0, 7.16)
ax.set_ylim(-0.35, 5.75)
ax.axis("off")

# ============================================================
# POSIÇÕES DOS PAINÉIS
# ============================================================

CX_E = 1.86
CX_D = 5.30

Y_SUP = 4.45
Y_INF = 1.55


# ============================================================
# FUNÇÕES DE DESENHO
# ============================================================

def desenhar_blocos(
    cx,
    cy,
    chars,
    subs=None,
    destaque=None,
    cor_sub=TEXTO_SUB,
    fs=12.0,
    sfs=10.0,
):
    xs = [cx + (i - (N - 1) / 2) * PASSO for i in range(N)]

    for i, (x, ch) in enumerate(zip(xs, chars)):
        invalido = destaque == i

        ax.add_patch(
            FancyBboxPatch(
                (x - LARGURA_BLOCO / 2, cy - LARGURA_BLOCO / 2),
                LARGURA_BLOCO,
                LARGURA_BLOCO,
                boxstyle="round,pad=0.015,rounding_size=0.035",
                facecolor=ERRO_FUNDO if invalido else CARTAO_FUNDO,
                edgecolor=ERRO_BORDA if invalido else CARTAO_BORDA,
                linewidth=1.0,
                zorder=3,
            )
        )

        ax.text(
            x, cy, ch,
            ha="center", va="center",
            color=ERRO_BORDA if invalido else TINTA,
            fontsize=fs, fontweight="bold", family="monospace", zorder=4,
        )

        if subs is not None:
            ax.text(
                x, cy - LARGURA_BLOCO / 2 - 0.17, str(subs[i]),
                ha="center", va="center",
                color=ERRO_BORDA if invalido else cor_sub,
                fontsize=sfs, zorder=4,
            )

    return xs


def titulo_painel(cx, y, texto, fs=11.0):
    ax.text(
        cx, y, texto,
        ha="center", va="center",
        color=TINTA, fontsize=fs, fontweight="bold", zorder=4,
    )


def seta_transicao(p0, p1, cor=ACO, lw=1.3):
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(arrowstyle="-|>", color=cor, lw=lw, mutation_scale=9),
        zorder=3,
    )


# ============================================================
# DIVISORES DA GRADE
# ============================================================

ax.plot([3.58, 3.58], [0.05, 5.55], color="#E2E8F0", lw=0.8, zorder=1)
ax.plot([0.05, 7.11], [3.00, 3.00], color="#E2E8F0", lw=0.8, zorder=1)


# ============================================================
# PAINEL 1 — DETECÇÕES BRUTAS
# ============================================================

titulo_painel(CX_E, 5.30, "1. Detecções brutas (por confiança)")

desenhar_blocos(
    CX_E,
    Y_SUP,
    [c for c, _ in ORDEM_BRUTA],
    subs=[fmt_pt(p, 2) for _, p in ORDEM_BRUTA],
)

seta_transicao(
    (CX_E + LARGURA_LINHA / 2 + 0.10, Y_SUP),
    (CX_D - LARGURA_LINHA / 2 - 0.12, Y_SUP),
)

ax.text(
    (CX_E + CX_D) / 2,
    Y_SUP + 0.29,
    "reordenar por\ncoordenada $x$",
    ha="center", va="center", color=ACO,
    fontsize=9.3, style="italic", zorder=4,
)


# ============================================================
# PAINEL 2 — REORDENAÇÃO ESPACIAL
# ============================================================

titulo_painel(CX_D, 5.30, "2. Reordenação espacial (esq. → dir.)")

desenhar_blocos(
    CX_D,
    Y_SUP,
    REORDENADA,
    subs=list(range(1, N + 1)),
    destaque=INDICE_ERRO,
)


# ============================================================
# PAINEL 3 — CORREÇÃO POSICIONAL
# ============================================================

titulo_painel(CX_E, 2.70, "3. Correção posicional (máscara esperada)")

desenhar_blocos(
    CX_E,
    Y_INF,
    REORDENADA,
    subs=MASCARA,
    destaque=INDICE_ERRO,
)


# ============================================================
# OPERAÇÃO DE CORREÇÃO
# ============================================================

fix_y = Y_INF - LARGURA_BLOCO / 2 - 0.48
fx0 = CX_E + (INDICE_ERRO - (N - 1) / 2) * PASSO - 0.30
fx1 = fx0 + 0.42
sz = 0.27

# ---- Caractere incorreto ----
ax.add_patch(
    FancyBboxPatch(
        (fx0 - sz / 2, fix_y - sz / 2), sz, sz,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=ERRO_FUNDO, edgecolor=ERRO_BORDA, linewidth=0.9, zorder=3,
    )
)
ax.text(
    fx0, fix_y, CARACTERE_BRUTO,
    ha="center", va="center", color=ERRO_BORDA,
    fontsize=10.0, fontweight="bold", family="monospace", zorder=4,
)

# ---- Seta de correção ----
seta_transicao(
    (fx0 + sz / 2 + 0.02, fix_y),
    (fx1 - sz / 2 - 0.02, fix_y),
    cor=TINTA,
    lw=1.1,
)

# ---- Caractere corrigido ----
ax.add_patch(
    FancyBboxPatch(
        (fx1 - sz / 2, fix_y - sz / 2), sz, sz,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=SUCESSO_FUNDO, edgecolor=SUCESSO_BORDA, linewidth=0.9, zorder=3,
    )
)
ax.text(
    fx1, fix_y, PLACA_FINAL[INDICE_ERRO],
    ha="center", va="center", color=SUCESSO_BORDA,
    fontsize=10.0, fontweight="bold", family="monospace", zorder=4,
)

# ---- Explicação da correção ----
ax.text(
    min((fx0 + fx1) / 2, 2.35),
    fix_y - 0.43,
    "posição 6 espera número (N);\naplica-se a regra 1↔I",
    ha="center", va="center", color=TEXTO_SUB,
    fontsize=9.2, zorder=4,
)


# ============================================================
# SETA — PAINEL 3 → PAINEL 4
# ============================================================

seta_transicao(
    (CX_E + LARGURA_LINHA / 2 + 0.10, Y_INF),
    (CX_D - LARGURA_LINHA / 2 - 0.12, Y_INF),
)

ax.text(
    (CX_E + CX_D) / 2,
    Y_INF + 0.29,
    "Validação\npor Regex",
    ha="center", va="center", color=ACO,
    fontsize=9.3, style="italic", zorder=4,
)


# ============================================================
# PAINEL 4 — VALIDAÇÃO POR REGEX
# ============================================================

titulo_painel(CX_D, 2.70, "4. Validação por Regex (string final)")

for i in range(N):
    x = CX_D + (i - (N - 1) / 2) * PASSO

    ax.add_patch(
        FancyBboxPatch(
            (x - LARGURA_BLOCO / 2, Y_INF - LARGURA_BLOCO / 2),
            LARGURA_BLOCO,
            LARGURA_BLOCO,
            boxstyle="round,pad=0.015,rounding_size=0.035",
            facecolor=SUCESSO_FUNDO, edgecolor=SUCESSO_BORDA, linewidth=1.0, zorder=3,
        )
    )

    ax.text(
        x, Y_INF, PLACA_FINAL[i],
        ha="center", va="center", color=SUCESSO_BORDA,
        fontsize=12.0, fontweight="bold", family="monospace", zorder=4,
    )

# ---- Expressão regular ----
ax.text(
    CX_D, Y_INF - LARGURA_BLOCO / 2 - 0.22, REGEX,
    ha="center", va="center", color=TEXTO_SUB,
    fontsize=10.5, family="monospace", zorder=4,
)

# ---- Resultado final ----
ax.text(
    CX_D, Y_INF - LARGURA_BLOCO / 2 - 0.47, "VÁLIDA — Padrão Mercosul",
    ha="center", va="center", color=SUCESSO_BORDA,
    fontsize=11.0, fontweight="bold", zorder=4,
)

# ============================================================
# EXPORTAÇÃO
# ============================================================

plt.tight_layout(pad=0.05)
plt.savefig("exemplo_regex_ieee_pt.png", format="png", bbox_inches="tight", dpi=300)
plt.savefig("exemplo_regex_ieee_pt.pdf", format="pdf", bbox_inches="tight")
plt.close(fig)

print("Gerado: exemplo_regex_ieee_pt.png e exemplo_regex_ieee_pt.pdf")
