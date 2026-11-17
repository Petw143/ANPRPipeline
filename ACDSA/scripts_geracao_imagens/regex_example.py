"""
Fig. 4 - Worked example of positional correction, resolving common OCR
ambiguities before syntactic validation. (IEEE single-column layout)

2x2 grid with portrait-oriented proportions and enlarged typography
for improved readability at IEEE single-column width.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ---- IEEE body font ----
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Nimbus Roman No9 L",
    "Times",
    "DejaVu Serif"
]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.monospace"] = [
    "Courier New",
    "DejaVu Sans Mono",
    "monospace"
]

# ---- Unified academic palette ----
INK          = "#0F172A"
STEEL        = "#2C4A63"
CARD_BG      = "#F8FAFC"
CARD_EDGE    = "#CBD5E1"
TEXT_SUB     = "#64748B"
DANGER_BG    = "#F5EBEB"
DANGER_EDGE  = "#9B2C2C"
SUCCESS_BG   = "#EDF1F5"
SUCCESS_EDGE = "#1C3D60"

# ---- Worked example data ----
PLATE_FINAL = ["F", "J", "B", "4", "E", "1", "2"]
MASK        = ["L", "L", "L", "N", "L", "N", "N"]
ERROR_IDX   = 5
RAW_CHAR    = "I"

RAW_ORDER = [
    ("2", .97),
    ("F", .95),
    ("4", .93),
    ("J", .91),
    ("I", .88),
    ("E", .85),
    ("B", .82)
]

REORDERED = ["F", "J", "B", "4", "E", "I", "2"]

REGEX = r"^[A-Z]{3}\d[A-Z]\d{2}$"

N = 7

# ---- Horizontal proportions preserved ----
TILE = 0.34
GAP = 0.045
STEP = TILE + GAP
ROW_W = N * TILE + (N - 1) * GAP

# ============================================================
# FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.16, 6.10),
    facecolor="#ffffff"
)

ax.set_facecolor("#ffffff")

ax.set_xlim(0, 7.16)
ax.set_ylim(-0.35, 5.75)

ax.axis("off")


# ============================================================
# PANEL POSITIONS
# ============================================================

CX_L = 1.86
CX_R = 5.30

Y_TOP = 4.45
Y_BOT = 1.55


# ============================================================
# DRAWING FUNCTIONS
# ============================================================

def tiles(
    cx,
    cy,
    chars,
    subs=None,
    hl=None,
    sub_color=TEXT_SUB,
    fs=12.0,
    sfs=10.0
):
    xs = [
        cx + (i - (N - 1) / 2) * STEP
        for i in range(N)
    ]

    for i, (x, ch) in enumerate(zip(xs, chars)):

        bad = (hl == i)

        ax.add_patch(
            FancyBboxPatch(
                (x - TILE / 2, cy - TILE / 2),
                TILE,
                TILE,
                boxstyle="round,pad=0.015,rounding_size=0.035",
                facecolor=DANGER_BG if bad else CARD_BG,
                edgecolor=DANGER_EDGE if bad else CARD_EDGE,
                linewidth=1.0,
                zorder=3
            )
        )

        ax.text(
            x,
            cy,
            ch,
            ha="center",
            va="center",
            color=DANGER_EDGE if bad else INK,
            fontsize=fs,
            fontweight="bold",
            family="monospace",
            zorder=4
        )

        if subs is not None:
            ax.text(
                x,
                cy - TILE / 2 - 0.17,
                str(subs[i]),
                ha="center",
                va="center",
                color=DANGER_EDGE if bad else sub_color,
                fontsize=sfs,
                zorder=4
            )

    return xs


def panel_title(cx, y, text):
    ax.text(
        cx,
        y,
        text,
        ha="center",
        va="center",
        color=INK,
        fontsize=12.0,
        fontweight="bold",
        zorder=4
    )


def hop(p0, p1, color=STEEL, lw=1.3):
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=9
        ),
        zorder=3
    )


# ============================================================
# GRID DIVIDERS
# ============================================================

ax.plot(
    [3.58, 3.58],
    [0.05, 5.55],
    color="#E2E8F0",
    lw=0.8,
    zorder=1
)

ax.plot(
    [0.05, 7.11],
    [3.00, 3.00],
    color="#E2E8F0",
    lw=0.8,
    zorder=1
)


# ============================================================
# PANEL 1 — RAW DETECTIONS
# ============================================================

panel_title(
    CX_L,
    5.30,
    "1. Raw detections (confidence order)"
)

tiles(
    CX_L,
    Y_TOP,
    [c for c, _ in RAW_ORDER],
    subs=[f"{p:.2f}" for _, p in RAW_ORDER]
)

hop(
    (
        CX_L + ROW_W / 2 + 0.10,
        Y_TOP
    ),
    (
        CX_R - ROW_W / 2 - 0.12,
        Y_TOP
    )
)

ax.text(
    (CX_L + CX_R) / 2,
    Y_TOP + 0.29,
    "reorder by\n$x$-coordinate",
    ha="center",
    va="center",
    color=STEEL,
    fontsize=9.5,
    style="italic",
    zorder=4
)


# ============================================================
# PANEL 2 — SPATIAL REORDERING
# ============================================================

panel_title(
    CX_R,
    5.30,
    "2. Spatial reordering (left → right)"
)

tiles(
    CX_R,
    Y_TOP,
    REORDERED,
    subs=list(range(1, N + 1)),
    hl=ERROR_IDX
)


# ============================================================
# PANEL 3 — POSITIONAL CORRECTION
# ============================================================

panel_title(
    CX_L,
    2.70,
    "3. Positional correction (expected mask)"
)

tiles(
    CX_L,
    Y_BOT,
    REORDERED,
    subs=MASK,
    hl=ERROR_IDX
)


# ============================================================
# CORRECTION OPERATION
# ============================================================

fix_y = Y_BOT - TILE / 2 - 0.48

fx0 = (
    CX_L
    + (ERROR_IDX - (N - 1) / 2) * STEP
    - 0.30
)

fx1 = fx0 + 0.42

# Slightly larger correction boxes
sz = 0.27


# ---- Wrong character ----

ax.add_patch(
    FancyBboxPatch(
        (
            fx0 - sz / 2,
            fix_y - sz / 2
        ),
        sz,
        sz,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=DANGER_BG,
        edgecolor=DANGER_EDGE,
        linewidth=0.9,
        zorder=3
    )
)

ax.text(
    fx0,
    fix_y,
    RAW_CHAR,
    ha="center",
    va="center",
    color=DANGER_EDGE,
    fontsize=10.0,
    fontweight="bold",
    family="monospace",
    zorder=4
)


# ---- Correction arrow ----

hop(
    (
        fx0 + sz / 2 + 0.02,
        fix_y
    ),
    (
        fx1 - sz / 2 - 0.02,
        fix_y
    ),
    color=INK,
    lw=1.1
)


# ---- Corrected character ----

ax.add_patch(
    FancyBboxPatch(
        (
            fx1 - sz / 2,
            fix_y - sz / 2
        ),
        sz,
        sz,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=SUCCESS_BG,
        edgecolor=SUCCESS_EDGE,
        linewidth=0.9,
        zorder=3
    )
)

ax.text(
    fx1,
    fix_y,
    PLATE_FINAL[ERROR_IDX],
    ha="center",
    va="center",
    color=SUCCESS_EDGE,
    fontsize=10.0,
    fontweight="bold",
    family="monospace",
    zorder=4
)


# ---- Correction explanation ----

ax.text(
    (fx0 + fx1) / 2,
    fix_y - 0.43,
    "position 6 expects a digit (N);\nrule 1↔I applies",
    ha="center",
    va="center",
    color=TEXT_SUB,
    fontsize=9.5,
    zorder=4
)


# ============================================================
# ARROW — PANEL 3 → PANEL 4
# ============================================================

hop(
    (
        CX_L + ROW_W / 2 + 0.10,
        Y_BOT
    ),
    (
        CX_R - ROW_W / 2 - 0.12,
        Y_BOT
    )
)

ax.text(
    (CX_L + CX_R) / 2,
    Y_BOT + 0.29,
    "Regex\nvalidation",
    ha="center",
    va="center",
    color=STEEL,
    fontsize=9.5,
    style="italic",
    zorder=4
)


# ============================================================
# PANEL 4 — REGEX VALIDATION
# ============================================================

panel_title(
    CX_R,
    2.70,
    "4. Regex validation (final string)"
)

tiles(
    CX_R,
    Y_BOT,
    PLATE_FINAL,
    sub_color=SUCCESS_EDGE,
    hl=None,
    fs=12.0,
    sfs=10.0
)


# ---- Repaint row as validated ----

for i in range(N):

    x = (
        CX_R
        + (i - (N - 1) / 2) * STEP
    )

    ax.add_patch(
        FancyBboxPatch(
            (
                x - TILE / 2,
                Y_BOT - TILE / 2
            ),
            TILE,
            TILE,
            boxstyle="round,pad=0.015,rounding_size=0.035",
            facecolor=SUCCESS_BG,
            edgecolor=SUCCESS_EDGE,
            linewidth=1.0,
            zorder=3
        )
    )

    ax.text(
        x,
        Y_BOT,
        PLATE_FINAL[i],
        ha="center",
        va="center",
        color=SUCCESS_EDGE,
        fontsize=12.0,
        fontweight="bold",
        family="monospace",
        zorder=4
    )


# ============================================================
# REGEX
# ============================================================

ax.text(
    CX_R,
    Y_BOT - TILE / 2 - 0.22,
    REGEX,
    ha="center",
    va="center",
    color=TEXT_SUB,
    fontsize=10.5,
    family="monospace",
    zorder=4
)


# ============================================================
# FINAL RESULT
# ============================================================

ax.text(
    CX_R,
    Y_BOT - TILE / 2 - 0.47,
    "MATCH — Mercosur standard",
    ha="center",
    va="center",
    color=SUCCESS_EDGE,
    fontsize=11.0,
    fontweight="bold",
    zorder=4
)


# ============================================================
# EXPORT
# ============================================================

plt.tight_layout(pad=0.05)

plt.savefig(
    "regex_example_ieee.png",
    format="png",
    bbox_inches="tight",
    dpi=300
)

plt.savefig(
    "regex_example_ieee.pdf",
    format="pdf",
    bbox_inches="tight"
)

plt.close()

print("ok")