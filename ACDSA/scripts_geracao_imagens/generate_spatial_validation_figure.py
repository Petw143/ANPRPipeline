import argparse
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from ultralytics import YOLO
from Functions.crop_placa import crop_placa
from Functions.is_placa_dentro_do_carro import calcular_score_compatibilidade

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["font.size"] = 9

COLOR_VEHICLE = "#1F77B4"
COLOR_EXPANDED = "#9467BD"
COLOR_PLATE = "#D62728"
COLOR_ARROW = "#D62728"
COLOR_TEXT = "#000000"
COLOR_GRAY = "#374151"
COLOR_BG = "#FFFFFF"

def expandir_bbox(bbox, tolerancia_percentual=0.05):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    largura = x2 - x1
    altura = y2 - y1
    margem_x = largura * tolerancia_percentual
    margem_y = altura * tolerancia_percentual
    return [x1 - margem_x, y1 - margem_y, x2 + margem_x, y2 + margem_y]

def centro_bbox(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def calcular_componentes_compatibilidade(carro_bbox, placa_bbox, tolerancia_percentual=0.05):
    carro_expandido = expandir_bbox(carro_bbox, tolerancia_percentual=tolerancia_percentual)
    x1_carro, y1_carro, x2_carro, y2_carro = carro_expandido
    x1_placa, y1_placa, x2_placa, y2_placa = [float(v) for v in placa_bbox]

    area_placa = max(0.0, x2_placa - x1_placa) * max(0.0, y2_placa - y1_placa)
    if area_placa <= 0:
        return {
            "score_sobreposicao": 0.0,
            "score_distancia": 0.0,
            "score_centro": 0.0,
            "score_geom": 0.0,
            "centro_dentro": False,
        }

    intersecao_x1 = max(x1_carro, x1_placa)
    intersecao_y1 = max(y1_carro, y1_placa)
    intersecao_x2 = min(x2_carro, x2_placa)
    intersecao_y2 = min(y2_carro, y2_placa)
    
    if intersecao_x2 <= intersecao_x1 or intersecao_y2 <= intersecao_y1:
        intersecao = 0.0
    else:
        intersecao = (intersecao_x2 - intersecao_x1) * (intersecao_y2 - intersecao_y1)

    score_sobreposicao = min(1.0, intersecao / area_placa)

    centro_carro_x = (x1_carro + x2_carro) / 2.0
    centro_carro_y = (y1_carro + y2_carro) / 2.0
    centro_placa_x = (x1_placa + x2_placa) / 2.0
    centro_placa_y = (y1_placa + y2_placa) / 2.0

    distancia_centros = ((centro_carro_x - centro_placa_x) ** 2 + (centro_carro_y - centro_placa_y) ** 2) ** 0.5
    diag_carro = (((x2_carro - x1_carro) ** 2) + ((y2_carro - y1_carro) ** 2)) ** 0.5
    if diag_carro <= 0:
        diag_carro = 1.0

    score_distancia = max(0.0, 1.0 - (distancia_centros / diag_carro))

    centro_dentro = (
        (centro_placa_x >= x1_carro)
        and (centro_placa_x <= x2_carro)
        and (centro_placa_y >= y1_carro)
        and (centro_placa_y <= y2_carro)
    )
    score_centro = 1.0 if centro_dentro else 0.0

    score_geom = (
        0.55 * score_sobreposicao
        + 0.30 * score_distancia
        + 0.15 * score_centro
    )

    return {
        "score_sobreposicao": round(score_sobreposicao, 3),
        "score_distancia": round(score_distancia, 3),
        "score_centro": round(score_centro, 3),
        "score_geom": round(score_geom, 3),
        "centro_dentro": centro_dentro,
    }

def desenhar_bbox(ax, bbox, cor, label, linestyle="-", lw=1.8):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1,
        linewidth=lw, edgecolor=cor, facecolor="none", linestyle=linestyle, zorder=5
    )
    ax.add_patch(rect)
    ax.text(
        x1, max(0, y1 - 6), label,
        color=cor, fontsize=7.5, weight="bold",
        bbox=dict(facecolor="white", edgecolor=cor, linewidth=0.8, alpha=0.9, boxstyle="round,pad=0.2"),
        zorder=7,
    )

def draw_panel_label(ax, label):
    ax.text(
        0.0, 1.03, label,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=10.5, weight="bold", color=COLOR_TEXT,
    )

def _choose_best_pair(results):
    boxes = results[0].boxes
    names = results[0].names
    carros = []
    placas = []

    for box in boxes:
        classe_id = int(box.cls[0])
        classe_nome = names[classe_id].lower()
        coords = box.xyxy[0].cpu().numpy().tolist()
        confianca = float(box.conf[0])

        if "car" in classe_nome or "carro" in classe_nome:
            carros.append((confianca, coords))
        elif "placa" in classe_nome or "plate" in classe_nome:
            placas.append((confianca, coords))

    if not carros or not placas:
        return None

    melhor = None
    melhor_score = -1.0

    for confianca_carro, carro_bbox in carros:
        for confianca_placa, placa_bbox in placas:
            score_geom = calcular_score_compatibilidade(carro_bbox, placa_bbox, tolerancia_percentual=0.05)
            score_total = score_geom + 0.01 * confianca_carro + 0.01 * confianca_placa

            if score_total > melhor_score:
                melhor_score = score_total
                melhor = {
                    "carro_bbox": carro_bbox, "placa_bbox": placa_bbox,
                    "conf_carro": confianca_carro, "conf_placa": confianca_placa,
                    "score_geom": score_geom, "score_total": score_total,
                }
    return melhor

def gerar_figura_validacao_espacial(
    imagem_path,
    modelo_deteccao_path="Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt",
    output_prefix="spatial_validation_figure",
    tolerancia_percentual=0.05,
    limiar_score=0.35,
    titulo=None,
):
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        raise ValueError(f"Erro ao carregar imagem: {imagem_path}")

    modelo = YOLO(modelo_deteccao_path, task="detect")
    results = modelo(imagem, verbose=False, save=False, show_conf=False, show_boxes=False, show_labels=False)

    melhor = _choose_best_pair(results)
    if melhor is None:
        raise ValueError("Não foi possível detectar simultaneamente carro e placa na imagem.")

    carro_bbox = melhor["carro_bbox"]
    placa_bbox = melhor["placa_bbox"]
    score_geom = melhor["score_geom"]
    score_total = melhor["score_total"]

    carro_expandido = expandir_bbox(carro_bbox, tolerancia_percentual=tolerancia_percentual)
    centro_carro = centro_bbox(carro_bbox)
    centro_placa = centro_bbox(placa_bbox)

    componentes = calcular_componentes_compatibilidade(
        carro_bbox,
        placa_bbox,
        tolerancia_percentual=tolerancia_percentual,
    )

    placa_crop = crop_placa(imagem, placa_bbox)
    decisao = "VALID" if score_total >= limiar_score else "OUT OF CONTEXT"

    fig, axes = plt.subplots(
        1, 2, figsize=(7.16, 4.2), dpi=300, facecolor=COLOR_BG,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.06},
    )

    ax_img, ax_meta = axes

    img_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    ax_img.imshow(img_rgb)
    ax_img.axis("off")
    draw_panel_label(ax_img, "(a) Detection and Spatial Relation")

    desenhar_bbox(ax_img, carro_bbox, COLOR_VEHICLE, "vehicle bbox", lw=1.8)
    desenhar_bbox(ax_img, placa_bbox, COLOR_PLATE, "plate bbox", lw=1.8)
    desenhar_bbox(ax_img, carro_expandido, COLOR_EXPANDED, "expanded vehicle bbox", linestyle="--", lw=1.5)

    ax_img.scatter(
        [centro_carro[0], centro_placa[0]], [centro_carro[1], centro_placa[1]],
        c=[COLOR_VEHICLE, COLOR_PLATE], s=35, edgecolors="white", linewidths=0.8, zorder=8,
    )
    ax_img.annotate(
        "", xy=centro_placa, xytext=centro_carro,
        arrowprops=dict(arrowstyle="-|>", color=COLOR_ARROW, lw=2.2, mutation_scale=11, shrinkA=4, shrinkB=5),
        zorder=7,
    )

    ax_img.text(
        0.02, 0.02,
        f"score_total = {score_total:.3f}   threshold = {limiar_score:.2f}\ndecision = {decisao}",
        transform=ax_img.transAxes, fontsize=8.6, va="bottom", ha="left", color=COLOR_TEXT,
        bbox=dict(facecolor="white", edgecolor=COLOR_GRAY, linewidth=0.5, alpha=0.97, boxstyle="round,pad=0.24"),
        zorder=10,
    )

    ax_meta.axis("off")
    draw_panel_label(ax_meta, "(b) Validation Metrics")

    ax_meta.text(0.0, 0.98, "Spatial validation score", fontsize=9.5, weight="bold", ha="left", va="top", color=COLOR_TEXT)
    ax_meta.text(0.0, 0.91, "Selected car/plate pair", fontsize=8.2, ha="left", va="top", color=COLOR_GRAY)

    table_rows = [
        ["Plate-overlap score", f"{componentes['score_sobreposicao']:.3f}"],
        ["Center-distance score", f"{componentes['score_distancia']:.3f}"],
        ["Centroid inside vehicle", str(componentes['centro_dentro'])],
        ["Weighted geometry score", f"{componentes['score_geom']:.3f}"],
        ["Confidence bonus", f"{0.01 * melhor['conf_carro'] + 0.01 * melhor['conf_placa']:.3f}"],
        ["Final score", f"{score_total:.3f}"],
        ["Accept threshold", f"{limiar_score:.2f}"],
    ]

    table = ax_meta.table(
        cellText=table_rows, colLabels=["Component", "Value"], colLoc="left", cellLoc="left",
        bbox=[0.0, 0.45, 1.0, 0.40],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)

    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_text_props(color=COLOR_TEXT)
        if row == 0:
            cell.set_text_props(weight="bold")

    ax_meta.axhline(y=0.85, xmin=0.0, xmax=1.0, color="black", linewidth=1.2)
    ax_meta.axhline(y=0.80, xmin=0.0, xmax=1.0, color="black", linewidth=0.8)
    ax_meta.axhline(y=0.45, xmin=0.0, xmax=1.0, color="black", linewidth=1.2)

    ax_meta.text(
        0.5, 0.38,
        "Rejects geometrically inconsistent detections before OCR.",
        fontsize=7.8, ha="center", va="top", color=COLOR_TEXT, style="italic",
        transform=ax_meta.transAxes,
    )

    if placa_crop is not None and placa_crop.size > 0:
        inset = ax_meta.inset_axes([0.15, 0.02, 0.70, 0.28])
        inset.imshow(cv2.cvtColor(placa_crop, cv2.COLOR_BGR2RGB))
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_edgecolor(COLOR_GRAY)
            spine.set_linewidth(0.8)
        inset.set_title("Plate Extracted Region", fontsize=8.2, pad=4, color=COLOR_TEXT, ha="center")

    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05)

    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=COLOR_BG)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor=COLOR_BG)
    plt.close(fig)

    return {
        "png": png_path, "pdf": pdf_path, "score_geom": score_geom, "score_total": score_total,
        "decision": decisao, "car_bbox": carro_bbox, "plate_bbox": placa_bbox, "expanded_car_bbox": carro_expandido,
    }

def main():
    parser = argparse.ArgumentParser(description="Generate a refined spatial validation figure using a real image.")
    parser.add_argument("--image", default="Dataset/Test/1.jpg", help="Input image path")
    parser.add_argument("--model", default="Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt", help="Detection model path")
    parser.add_argument("--output-prefix", default="spatial_validation_refined", help="Output file prefix")
    parser.add_argument("--title", default=None, help="Optional title for panel (a)")
    parser.add_argument("--threshold", type=float, default=0.35, help="Acceptance threshold")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Expanded vehicle margin")
    args = parser.parse_args()

    result = gerar_figura_validacao_espacial(
        imagem_path=args.image, modelo_deteccao_path=args.model, output_prefix=args.output_prefix,
        limiar_score=args.threshold, tolerancia_percentual=args.tolerance, titulo=args.title,
    )
    print(f"Generated: {result['png']} and {result['pdf']}")

if __name__ == "__main__":
    main()