"""
Gera figura comparativa entre os padrões de placas veiculares Mercosul e RENAVAM em português.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Configura o Matplotlib para estilo acadêmico (fonte serifada)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = [
    "Times New Roman",
    "Liberation Serif",
    "Nimbus Roman",
    "Times",
    "DejaVu Serif",
]
plt.rcParams["font.size"] = 14


def criar_comparacao_placas(
    caminho_mercosul,
    caminho_renavam,
    arquivo_saida="comparacao_padroes_placas_pt.png",
):
    """Cria uma figura comparativa vertical de dois padrões de placas em estilo acadêmico."""
    if not os.path.exists(caminho_mercosul) or not os.path.exists(caminho_renavam):
        print("Aviso: Caminhos das imagens reais não encontrados. Gerando imagens ilustrativas para demonstração...")
        img_mercosul = np.ones((200, 600, 3)) * [0.9, 0.9, 1.0]  # Azul claro
        img_renavam = np.ones((200, 600, 3)) * [0.8, 0.8, 0.8]   # Cinza claro
    else:
        img_mercosul_pil = Image.open(caminho_mercosul).convert("RGB")
        img_renavam_pil = Image.open(caminho_renavam).convert("RGB")

        tamanho_alvo = (600, 200)
        try:
            filtro_reamostragem = Image.Resampling.LANCZOS
        except AttributeError:
            filtro_reamostragem = Image.LANCZOS

        img_mercosul = np.array(img_mercosul_pil.resize(tamanho_alvo, filtro_reamostragem))
        img_renavam = np.array(img_renavam_pil.resize(tamanho_alvo, filtro_reamostragem))

    fig, axes = plt.subplots(2, 1, figsize=(6, 5))

    # --- Placa Mercosul ---
    axes[0].imshow(img_mercosul)
    axes[0].set_title("(a) Padrão Mercosul — LLLNLNN", pad=10, loc="center")
    axes[0].axis("off")

    # --- Placa RENAVAM (padrão antigo) ---
    axes[1].imshow(img_renavam)
    axes[1].set_title("(b) Padrão Brasileiro Antigo (RENAVAM) — LLLNNNN", pad=10, loc="center")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(arquivo_saida, dpi=300, bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"Sucesso! Figura salva como '{arquivo_saida}' em 300 DPI.")


def main():
    parser = argparse.ArgumentParser(
        description="Gera uma figura comparando os padrões de placas Mercosul e RENAVAM em português."
    )
    parser.add_argument("--mercosul", default="placa-mercosul.png", help="Caminho da imagem de placa Mercosul")
    parser.add_argument("--renavam", default="placa-renavam.jpg", help="Caminho da imagem de placa RENAVAM")
    parser.add_argument(
        "--output",
        default="comparacao_padroes_placas_pt.png",
        help="Nome do arquivo PNG de saída",
    )
    args = parser.parse_args()

    criar_comparacao_placas(args.mercosul, args.renavam, args.output)


if __name__ == "__main__":
    main()
