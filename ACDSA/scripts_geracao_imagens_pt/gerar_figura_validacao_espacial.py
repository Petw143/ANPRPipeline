"""
Gera a figura de validação espacial veículo–placa em português a partir de uma imagem real.
"""

import argparse
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Functions.crop_placa import crop_placa
from Functions.is_placa_dentro_do_carro import calcular_score_compatibilidade

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Times",
    "DejaVu Serif",
]
plt.rcParams["font.size"] = 9

COR_VEICULO = "#1F77B4"
COR_EXPANDIDA = "#9467BD"
COR_PLACA = "#D62728"
COR_SETA = "#D62728"
COR_TEXTO = "#000000"
COR_CINZA = "#374151"
COR_FUNDO = "#FFFFFF"


def fmt_pt(valor, casas=2):
    """Formata um número decimal utilizando vírgula como separador."""
    return f"{valor:.{casas}f}".replace(".", ",")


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


def desenhar_rotulo_painel(ax, label):
    ax.text(
        0.0, 1.03, label,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=10.5, weight="bold", color=COR_TEXTO,
    )


def _escolher_melhor_par(results):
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
                    "carro_bbox": carro_bbox,
                    "placa_bbox": placa_bbox,
                    "conf_carro": confianca_carro,
                    "conf_placa": confianca_placa,
                    "score_geom": score_geom,
                    "score_total": score_total,
                }
    return melhor


def gerar_figura_validacao_espacial(
    imagem_path,
    modelo_deteccao_path="Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt",
    output_prefix="validacao_espacial_pt",
    tolerancia_percentual=0.05,
    limiar_score=0.35,
    titulo=None,
):
    """Executa detecção na imagem e gera a figura de validação espacial em PNG e PDF."""
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        raise ValueError(f"Erro ao carregar imagem: {imagem_path}")

    modelo = YOLO(modelo_deteccao_path, task="detect")
    results = modelo(imagem, verbose=False, save=False, show_conf=False, show_boxes=False, show_labels=False)

    melhor = _escolher_melhor_par(results)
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
    decisao = "VÁLIDA" if score_total >= limiar_score else "FORA DE CONTEXTO"

    fig, axes = plt.subplots(
        1, 2, figsize=(7.16, 4.2), dpi=300, facecolor=COR_FUNDO,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.06},
    )

    ax_img, ax_meta = axes

    img_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    ax_img.imshow(img_rgb)
    ax_img.axis("off")
    desenhar_rotulo_painel(ax_img, titulo or "(a) Detecção e Relação Espacial")

    desenhar_bbox(ax_img, carro_bbox, COR_VEICULO, "bbox do veículo", lw=1.8)
    desenhar_bbox(ax_img, placa_bbox, COR_PLACA, "bbox da placa", lw=1.8)
    desenhar_bbox(ax_img, carro_expandido, COR_EXPANDIDA, "bbox expandida do veículo", linestyle="--", lw=1.5)

    ax_img.scatter(
        [centro_carro[0], centro_placa[0]], [centro_carro[1], centro_placa[1]],
        c=[COR_VEICULO, COR_PLACA], s=35, edgecolors="white", linewidths=0.8, zorder=8,
    )
    ax_img.annotate(
        "", xy=centro_placa, xytext=centro_carro,
        arrowprops=dict(arrowstyle="-|>", color=COR_SETA, lw=2.2, mutation_scale=11, shrinkA=4, shrinkB=5),
        zorder=7,
    )

    ax_img.text(
        0.02, 0.02,
        f"escore_total = {fmt_pt(score_total, 3)}   limiar = {fmt_pt(limiar_score, 2)}\ndecisão = {decisao}",
        transform=ax_img.transAxes, fontsize=8.6, va="bottom", ha="left", color=COR_TEXTO,
        bbox=dict(facecolor="white", edgecolor=COR_CINZA, linewidth=0.5, alpha=0.97, boxstyle="round,pad=0.24"),
        zorder=10,
    )

    ax_meta.axis("off")
    desenhar_rotulo_painel(ax_meta, "(b) Métricas de Validação")

    ax_meta.text(0.0, 0.98, "Escore de validação espacial", fontsize=9.5, weight="bold", ha="left", va="top", color=COR_TEXTO)
    ax_meta.text(0.0, 0.91, "Par veículo/placa selecionado", fontsize=8.2, ha="left", va="top", color=COR_CINZA)

    bonus_conf = 0.01 * melhor["conf_carro"] + 0.01 * melhor["conf_placa"]
    linhas_tabela = [
        ["Escore de sobreposição", fmt_pt(componentes["score_sobreposicao"], 3)],
        ["Escore de distância central", fmt_pt(componentes["score_distancia"], 3)],
        ["Centroide no veículo", "Sim" if componentes["centro_dentro"] else "Não"],
        ["Escore geométrico ponderado", fmt_pt(componentes["score_geom"], 3)],
        ["Bônus de confiança", fmt_pt(bonus_conf, 3)],
        ["Escore final", fmt_pt(score_total, 3)],
        ["Limiar de aceitação", fmt_pt(limiar_score, 2)],
    ]

    tabela = ax_meta.table(
        cellText=linhas_tabela,
        colLabels=["Componente", "Valor"],
        colWidths=[0.74, 0.26],
        colLoc="left",
        cellLoc="left",
        bbox=[0.0, 0.45, 1.0, 0.40],
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(8.0)

    for (row, col), cell in tabela.get_celld().items():
        cell.set_linewidth(0)
        cell.set_text_props(color=COR_TEXTO)
        if row == 0:
            cell.set_text_props(weight="bold")

    ax_meta.axhline(y=0.85, xmin=0.0, xmax=1.0, color="black", linewidth=1.2)
    ax_meta.axhline(y=0.80, xmin=0.0, xmax=1.0, color="black", linewidth=0.8)
    ax_meta.axhline(y=0.45, xmin=0.0, xmax=1.0, color="black", linewidth=1.2)

    ax_meta.text(
        0.5, 0.39,
        "Rejeita detecções geometricamente\ninconsistentes antes do OCR.",
        fontsize=7.6, ha="center", va="top", color=COR_TEXTO, style="italic",
        linespacing=1.15, transform=ax_meta.transAxes,
    )

    if placa_crop is not None and placa_crop.size > 0:
        inset = ax_meta.inset_axes([0.15, 0.02, 0.70, 0.25])
        inset.imshow(cv2.cvtColor(placa_crop, cv2.COLOR_BGR2RGB))
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_edgecolor(COR_CINZA)
            spine.set_linewidth(0.8)
        inset.set_title("Região Extraída da Placa", fontsize=8.2, pad=4, color=COR_TEXTO, ha="center")

    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05)

    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=COR_FUNDO)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor=COR_FUNDO)
    plt.close(fig)

    return {
        "png": png_path,
        "pdf": pdf_path,
        "score_geom": score_geom,
        "score_total": score_total,
        "decision": decisao,
        "car_bbox": carro_bbox,
        "plate_bbox": placa_bbox,
        "expanded_car_bbox": carro_expandido,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Gera uma figura refinada de validação espacial em português utilizando uma imagem real."
    )
    parser.add_argument("--image", default="Dataset/Test/1.jpg", help="Caminho da imagem de entrada")
    parser.add_argument(
        "--model",
        default="Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt",
        help="Caminho do modelo de detecção",
    )
    parser.add_argument("--output-prefix", default="validacao_espacial_pt", help="Prefixo dos arquivos de saída")
    parser.add_argument("--title", default=None, help="Título opcional para o painel (a)")
    parser.add_argument("--threshold", type=float, default=0.35, help="Limiar de aceitação")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Margem percentual de expansão do veículo")
    args = parser.parse_args()

    resultado = gerar_figura_validacao_espacial(
        imagem_path=args.image,
        modelo_deteccao_path=args.model,
        output_prefix=args.output_prefix,
        limiar_score=args.threshold,
        tolerancia_percentual=args.tolerance,
        titulo=args.title,
    )
    print(f"Gerado: {resultado['png']} e {resultado['pdf']}")


if __name__ == "__main__":
    main()
