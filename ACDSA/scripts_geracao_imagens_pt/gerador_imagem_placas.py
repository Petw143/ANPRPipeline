"""
Gera figura comparativa entre os padrões de placas veiculares Mercosul e RENAVAM em português.
"""

import argparse
import os
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Configura o Matplotlib para estilo acadêmico (fonte serifada e texto vetorial Type 42)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Times",
    "DejaVu Serif",
]
plt.rcParams["font.size"] = 14
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def _extrair_paineis_imagem_combinada(caminho_combinada):
    """Carrega a figura combinada em memória e recorta as duas placas em alta resolução."""
    arr = np.array(Image.open(caminho_combinada).convert("RGB"))
    nao_branco = (arr < 252).any(axis=2)
    linhas = nao_branco.any(axis=1)

    bandas = []
    em_banda = False
    inicio = 0
    for idx, ativo in enumerate(linhas):
        if ativo and not em_banda:
            inicio = idx
            em_banda = True
        elif not ativo and em_banda:
            bandas.append((inicio, idx - 1))
            em_banda = False
    if em_banda:
        bandas.append((inicio, len(linhas) - 1))

    bandas_placas = [b for b in bandas if (b[1] - b[0] + 1) > 200]
    if len(bandas_placas) < 2:
        raise RuntimeError(
            f"Esperadas 2 bandas horizontais de placas (>200 px) em '{caminho_combinada}', "
            f"encontradas {len(bandas_placas)}: {bandas}"
        )

    recortes = []
    for y0, y1 in bandas_placas[:2]:
        xs = np.where(nao_branco[y0 : y1 + 1].any(axis=0))[0]
        x0, x1 = int(xs[0]), int(xs[-1])
        recortes.append(arr[y0 : y1 + 1, x0 : x1 + 1].copy())
    return recortes[0], recortes[1]


def criar_comparacao_placas(
    caminho_mercosul,
    caminho_renavam,
    arquivo_saida="comparacao_padroes_placas_pt.png",
    arquivo_saida_pdf=None,
    fonte_combinada="TCC02/imagens_pt/comparacao_padroes_placas_pt.png",
):
    """Cria uma figura comparativa vertical de dois padrões de placas em estilo acadêmico."""
    if os.path.exists(caminho_mercosul) and os.path.exists(caminho_renavam):
        img_mercosul_pil = Image.open(caminho_mercosul).convert("RGB")
        img_renavam_pil = Image.open(caminho_renavam).convert("RGB")
        img_mercosul = np.array(img_mercosul_pil)
        img_renavam = np.array(img_renavam_pil)
    elif fonte_combinada and os.path.exists(fonte_combinada):
        # Lê os recortes em memória antes de sobrescrever qualquer arquivo de saída
        img_mercosul, img_renavam = _extrair_paineis_imagem_combinada(fonte_combinada)
    else:
        print("Aviso: Caminhos das imagens reais não encontrados. Gerando imagens ilustrativas para demonstração...")
        img_mercosul = np.ones((200, 600, 3)) * [0.9, 0.9, 1.0]  # Azul claro
        img_renavam = np.ones((200, 600, 3)) * [0.8, 0.8, 0.8]   # Cinza claro

    fig, axes = plt.subplots(2, 1, figsize=(6, 5))

    # --- Placa Mercosul ---
    axes[0].imshow(img_mercosul)
    axes[0].set_title("(a) Padrão Mercosul — LLLNLNN", pad=10, loc="center")
    axes[0].axis("off")

    # --- Placa RENAVAM ---
    axes[1].imshow(img_renavam)
    axes[1].set_title("(b) Padrão RENAVAM — LLLNNNN", pad=10, loc="center")
    axes[1].axis("off")

    plt.tight_layout()

    caminho_png = Path(arquivo_saida)
    caminho_pdf = Path(arquivo_saida_pdf) if arquivo_saida_pdf else caminho_png.with_suffix(".pdf")
    caminho_png.parent.mkdir(parents=True, exist_ok=True)
    caminho_pdf.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(caminho_png, dpi=300, bbox_inches="tight", transparent=False)
    plt.savefig(caminho_pdf, format="pdf", bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"Sucesso! Figura salva como '{caminho_png}' (300 DPI) e '{caminho_pdf}' (PDF).")
    return caminho_png, caminho_pdf


def main():
    parser = argparse.ArgumentParser(
        description="Gera uma figura comparando os padrões de placas Mercosul e RENAVAM em português."
    )
    parser.add_argument("--mercosul", default="placa-mercosul.png", help="Caminho da imagem de placa Mercosul")
    parser.add_argument("--renavam", default="placa-renavam.jpg", help="Caminho da imagem de placa RENAVAM")
    parser.add_argument(
        "--fonte-combinada",
        default="TCC02/imagens_pt/comparacao_padroes_placas_pt.png",
        help="Imagem combinada de fallback para extrair as duas placas em alta resolução",
    )
    parser.add_argument(
        "--output",
        default="TCC02/imagens_pt/comparacao_padroes_placas_pt.png",
        help="Nome do arquivo PNG de saída",
    )
    parser.add_argument(
        "--output-pdf",
        default=None,
        help="Caminho do arquivo PDF vetorial de saída (padrão: mesmo caminho do PNG com .pdf)",
    )
    parser.add_argument(
        "--mirror-dirs",
        nargs="*",
        default=["ACDSA/imagens_pt", "TCC02/ECO_artigo_TCC02/imagens_pt"],
        help="Diretórios adicionais para espelhar os arquivos PNG e PDF gerados",
    )
    args = parser.parse_args()

    caminho_png, caminho_pdf = criar_comparacao_placas(
        args.mercosul,
        args.renavam,
        arquivo_saida=args.output,
        arquivo_saida_pdf=args.output_pdf,
        fonte_combinada=args.fonte_combinada,
    )

    for mirror in args.mirror_dirs:
        if not mirror:
            continue
        dir_destino = Path(mirror)
        dir_destino.mkdir(parents=True, exist_ok=True)
        for origem in (caminho_png, caminho_pdf):
            destino = dir_destino / origem.name
            if origem.resolve() != destino.resolve():
                shutil.copy2(origem, destino)
                print(f"Espelhado: {destino}")


if __name__ == "__main__":
    main()
