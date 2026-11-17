import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

# Configure Segoe UI with standard sans-serif fallbacks
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

# Canvas dimensions calibrated for single-column IEEE layout (compact, high legibility)
fig, ax = plt.subplots(figsize=(7.2, 10.8), facecolor='#ffffff')
ax.set_facecolor('#ffffff')
ax.set_xlim(0, 10)
ax.set_ylim(0, 16.5)
ax.axis("off")

# Unified academic palette consistent with the funnel diagram
COLOR_SLATE_DARK = "#0F172A"       # Primary text and container titles
COLOR_NAVY_DEEP  = "#1C3D60"       # Transform actions
COLOR_STEEL_BLUE = "#206894"       # Decision nodes & active paths
COLOR_CARD_BG    = "#F8FAFC"       # Light neutral container background
COLOR_CARD_EDGE  = "#CBD5E1"       # Subtle border
COLOR_BYPASS     = "#475569"       # Muted slate for safe/conservative fallback exits
COLOR_TEXT_MAIN  = "#1E293B"       # Body text

def draw_card(x, y, w, h, title, subtitle=None, bg_color="#FFFFFF", border_color=COLOR_SLATE_DARK, lw=1.2, text_color=COLOR_TEXT_MAIN):
    """Draws a refined rounded card with title and optional descriptive subtitle."""
    card = FancyBboxPatch(
        (x - w / 2.0, y - h / 2.0), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=lw,
        zorder=3
    )
    ax.add_patch(card)
    
    if subtitle:
        ax.text(x, y + h * 0.16, title, ha="center", va="center", color=text_color, fontsize=8.5, fontweight="bold", zorder=4)
        ax.text(x, y - h * 0.20, subtitle, ha="center", va="center", color="#64748B", fontsize=7.2, zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center", color=text_color, fontsize=8.5, fontweight="bold", zorder=4)

def draw_diamond(x, y, w, h, text, bg_color="#FFFFFF", border_color=COLOR_STEEL_BLUE):
    """Draws a classic decision diamond node."""
    diamond = Polygon([
        [x, y + h / 2.0],
        [x + w / 2.0, y],
        [x, y - h / 2.0],
        [x - w / 2.0, y]
    ], closed=True, facecolor=bg_color, edgecolor=border_color, linewidth=1.3, zorder=4)
    ax.add_patch(diamond)
    ax.text(x, y, text, ha="center", va="center", color=COLOR_SLATE_DARK, fontsize=7.8, fontweight="bold", zorder=5)

def draw_arrow(start, end, text=None, text_pos=None, text_color="#0F172A", color="#334155", lw=1.2, style="-|>"):
    """Draws a clean directional arrow with optional decision label."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            mutation_scale=10
        ),
        zorder=3
    )
    if text and text_pos:
        ax.text(
            text_pos[0], text_pos[1], text,
            ha="center", va="center",
            color=text_color, fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", facecolor="#ffffff", edgecolor="none"),
            zorder=5
        )

# Phase 1 Background Container
p1_box = FancyBboxPatch(
    (0.4, 8.8), 9.2, 5.8,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC",
    edgecolor="#94A3B8",
    linestyle="--",
    linewidth=1.0,
    zorder=1
)
ax.add_patch(p1_box)
ax.text(0.7, 14.3, "PHASE 1: INCLINATION ESTIMATION & EARLY-EXIT", color="#334155", fontsize=8.0, fontweight="bold", zorder=2)

# Phase 2 Background Container
p2_box = FancyBboxPatch(
    (0.4, 1.8), 9.2, 6.7,
    boxstyle="round,pad=0.03,rounding_size=0.10",
    facecolor="#F8FAFC",
    edgecolor="#94A3B8",
    linestyle="--",
    linewidth=1.0,
    zorder=1
)
ax.add_patch(p2_box)
ax.text(0.7, 8.2, "PHASE 2: TIERED GEOMETRIC RECTIFICATION (HOMOGRAPHY)", color="#334155", fontsize=8.0, fontweight="bold", zorder=2)

# Input node
draw_card(4.2, 15.6, 4.4, 0.65, "Validated Plate Crop", "Numeric & positive area bounds verified", bg_color="#FFFFFF", border_color="#0F172A")

# Preprocessing: Edge & Lines
draw_card(4.2, 13.3, 4.4, 0.85, "Line Orientation Estimation", "Grayscale → Canny → HoughLinesP", bg_color="#FFFFFF")
draw_arrow((4.2, 15.25), (4.2, 13.75))

# Decision 1: Angle check
draw_diamond(4.2, 11.5, 3.4, 1.2, "Mean Angle\nθ ≤ 3° ?")
draw_arrow((4.2, 12.85), (4.2, 12.1))

# Early Exit Bypass (Upright plate)
draw_card(8.2, 11.5, 2.2, 0.75, "Skip Transform", "Plate sufficiently upright", bg_color="#F1F5F9", border_color=COLOR_BYPASS)
draw_arrow((5.9, 11.5), (7.1, 11.5), text="YES", text_pos=(6.45, 11.7))

# Arrow from Early Exit straight down to Output
ax.plot([8.2, 8.2], [11.1, 0.8], color=COLOR_BYPASS, lw=1.2, linestyle=":", zorder=2)
draw_arrow((8.2, 0.8), (6.3, 0.8), color=COLOR_BYPASS)

# Proceed to Phase 2
draw_arrow((4.2, 10.9), (4.2, 9.65), text="NO\n(θ > 3°)", text_pos=(3.7, 10.25))

# Phase 2 Entry: Contour processing
draw_card(4.2, 9.2, 4.4, 0.85, "Contour Approximation", "Adaptive Threshold → Morph → Contours", bg_color="#FFFFFF")

# Decision 2: 4-Vertex Polygon
draw_diamond(4.2, 7.3, 3.6, 1.2, "4-Vertex Polygon\nDetected?")
draw_arrow((4.2, 8.75), (4.2, 7.9))

# Path A: Full Perspective Transform (Homography)
draw_card(1.8, 5.7, 2.4, 0.80, "Full Homography", "warpPerspective()", bg_color="#F0F7FF", border_color=COLOR_NAVY_DEEP)
# Orthogonal routing: Left and down
ax.plot([2.4, 1.8], [7.3, 7.3], color="#334155", lw=1.2, zorder=2)
draw_arrow((1.8, 7.3), (1.8, 6.1), text="YES", text_pos=(2.15, 7.5))

# Decision 3: Fallback to minAreaRect
draw_diamond(5.2, 5.7, 3.2, 1.2, "Valid\nminAreaRect?")
draw_arrow((4.2, 6.7), (5.2, 6.3), text="NO", text_pos=(4.4, 6.55))

# Path B: minAreaRect Rotation
draw_card(4.0, 4.1, 2.3, 0.75, "Bounding Rotation", "minAreaRect Transform", bg_color="#F8FAFC", border_color=COLOR_STEEL_BLUE)
draw_arrow((4.3, 5.1), (4.0, 4.5), text="YES", text_pos=(3.9, 4.9))

# Path C: Conservative Fallback (Return unmodified)
draw_card(6.7, 4.1, 2.4, 0.75, "Pass Unmodified", "Zero contour found", bg_color="#F1F5F9", border_color=COLOR_BYPASS)
draw_arrow((6.1, 5.1), (6.7, 4.5), text="NO", text_pos=(6.6, 4.9))

# Output node
draw_card(4.2, 0.8, 4.0, 0.75, "Rectified Plate Output", "Ready for Enhancement & Classification", bg_color="#0F172A", border_color="#0F172A", text_color="#FFFFFF")

# Routing paths to Output
# From Full Homography
ax.plot([1.8, 1.8, 3.2], [5.3, 1.9, 1.9], color=COLOR_NAVY_DEEP, lw=1.2, zorder=2)
draw_arrow((3.2, 1.9), (3.6, 1.2), color=COLOR_NAVY_DEEP)

# From minAreaRect
ax.plot([4.0, 4.0], [3.7, 1.2], color="#334155", lw=1.1, zorder=2)

# From Conservative fallback
ax.plot([6.7, 6.7, 4.8], [3.7, 1.9, 1.9], color=COLOR_BYPASS, lw=1.1, zorder=2)
draw_arrow((4.8, 1.9), (4.4, 1.2), color=COLOR_BYPASS)

# Conservative design callout badge
callout_badge = FancyBboxPatch(
    (0.6, 2.05), 8.8, 0.40,
    boxstyle="round,pad=0.01,rounding_size=0.04",
    facecolor="#EFF6FF",
    edgecolor="#93C5FD",
    linewidth=0.8,
    zorder=2
)
ax.add_patch(callout_badge)
ax.text(
    5.0, 2.25,
    "Fail-Safe Philosophy: Perspective warp is applied conditionally; ill-defined crops pass unmodified to prevent synthetic distortion.",
    ha="center", va="center",
    color="#1E40AF", fontsize=6.8, fontstyle="italic",
    zorder=3
)

plt.tight_layout()

# Matricial image (Raster PNG at 300 DPI - suitable for digital previews and strict raster requirements)
plt.savefig("perspective_correction_flowchart.png", format="png", bbox_inches="tight", dpi=300)

# Vector graphic (PDF - suitable for camera-ready IEEE LaTeX compilation)
plt.savefig("perspective_correction_flowchart.pdf", format="pdf", bbox_inches="tight", dpi=300)

print("Flowchart successfully generated:")
print(" - Matricial (Raster) image: perspective_correction_flowchart.png (300 DPI)")
print(" - Vector graphic: perspective_correction_flowchart.pdf")