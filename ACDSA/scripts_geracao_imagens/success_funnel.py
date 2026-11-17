import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

stages = [
    {
        "name": "Input Images",
        "count": 172,
        "pct_total": 100.0,
        "detail": "Independent end-to-end evaluation set"
    },
    {
        "name": "Vehicle & Plate Detection",
        "count": 167,
        "pct_total": 97.1,
        "detail": "Valid vehicle–plate detections"
    },
    {
        "name": "Plate Type Classification",
        "count": 161,
        "pct_total": 93.6,
        "detail": "96.4% conditional accuracy"
    },
    {
        "name": "Syntactic Regex Validation",
        "count": 130,
        "pct_total": 75.6,
        "detail": "77.8% compliance\n(incl. 11 salvaged plates)"
    },
    {
        "name": "Strict End-to-End Success",
        "count": 115,
        "pct_total": 66.9,
        "detail": "Exact-match criterion"
    }
]

fig, ax = plt.subplots(
    figsize=(9, 6),
    facecolor='#ffffff'
)
ax.set_facecolor('#ffffff')

tier_colors = [
    "#0F172A", "#19283E", "#1C3D60", "#1B5279", "#206894"
]

tier_height = 0.35
gap = 0.04
total_stages = len(stages)

trapezoid_widths = [
    (8.6, 8.1),
    (7.9, 7.3),
    (7.1, 6.4),
    (6.2, 5.4),
    (5.2, 4.3)
]

y_positions = []
offset_x = -1

for i, stage in enumerate(stages):
    w_top, w_bottom = trapezoid_widths[i]

    y_bottom = (total_stages - 1 - i) * (tier_height + gap)
    y_top = y_bottom + tier_height

    y_positions.append((y_bottom, y_top, (w_top + w_bottom) / 2.0))

    poly_pts = [
        [-w_top / 2.0 + offset_x, y_top],
        [ w_top / 2.0 + offset_x, y_top],
        [ w_bottom / 2.0 + offset_x, y_bottom],
        [-w_bottom / 2.0 + offset_x, y_bottom]
    ]

    tier_polygon = Polygon(
        poly_pts, closed=True, facecolor=tier_colors[i],
        edgecolor="#0F172A", linewidth=1.0, zorder=3
    )
    ax.add_patch(tier_polygon)

    ax.plot(
        [-w_top / 2.0 + 0.05 + offset_x, w_top / 2.0 - 0.05 + offset_x],
        [y_top - 0.02, y_top - 0.02],
        color="#FFFFFF", alpha=0.20, linewidth=1.0, zorder=4
    )

    if i == 0 or i == 4:
        ax.text(offset_x, y_bottom + tier_height * 0.63, stage["name"], ha="center", va="center", color="#FFFFFF", fontsize=14.0, fontweight="bold", zorder=5)
        ax.text(offset_x, y_bottom + tier_height * 0.28, f"N = {stage['count']} ({stage['pct_total']:.1f}%)\n{stage['detail']}", ha="center", va="center", color="#E2E8F0" if i == 0 else "#F8FAFC", fontsize=12.0, linespacing=1.15, zorder=5)
    else:
        ax.text(offset_x, y_bottom + tier_height * 0.62, stage["name"], ha="center", va="center", color="#FFFFFF", fontsize=13.5, fontweight="bold", zorder=5)
        ax.text(offset_x, y_bottom + tier_height * 0.28, f"N = {stage['count']} ({stage['pct_total']:.1f}%)  —  {stage['detail']}", ha="center", va="center", color="#E2E8F0", fontsize=12.0, zorder=5)

drop_items = [
    {"stage": 1, "text": "-5 Missed detections\n(2.9%)"},
    {"stage": 2, "text": "-6 Misclassified\n(3.6%)"},
    {"stage": 3, "text": "-37 Unrecoverable syntax\nerrors"},
    {"stage": 4, "text": "-15 Character recognition\nerrors"}
]

box_w = 3.7
box_h = 0.3
x_box_start = 3.5

for item in drop_items:
    i = item["stage"]
    y_prev_bottom = y_positions[i - 1][0]
    y_curr_top = y_positions[i][1]
    y_mid = (y_prev_bottom + y_curr_top) / 2.0
    
    w_bottom_prev = trapezoid_widths[i-1][1]
    x_arrow_start = (w_bottom_prev / 2.0) + 0.15 + offset_x

    ax.annotate(
        "", xy=(x_box_start, y_mid), xytext=(x_arrow_start, y_mid),
        arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.1, mutation_scale=9),
        zorder=2
    )

    drop_badge = FancyBboxPatch(
        (x_box_start, y_mid - (box_h / 2.0)), box_w, box_h,
        boxstyle="round,pad=0.01,rounding_size=0.05",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=4
    )
    ax.add_patch(drop_badge)

    ax.text(
        x_box_start + (box_w / 2.0), y_mid, item["text"], ha="center", va="center", color="#334155",
        fontsize=12.0, fontweight="bold", linespacing=1.05, zorder=5
    )

ax.set_xlim(-6.2, 8.2)
ax.set_ylim(-0.2, total_stages * (tier_height + gap) + 0.2)
ax.axis("off")

plt.tight_layout()

plt.savefig("pipeline_results_funnel.png", format="png", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight")
plt.savefig("pipeline_results_funnel.pdf", format="pdf", dpi=300, facecolor="#ffffff", edgecolor="none", bbox_inches="tight")