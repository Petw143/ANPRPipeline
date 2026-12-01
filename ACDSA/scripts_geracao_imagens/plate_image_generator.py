import argparse
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import os
from pathlib import Path
from PIL import Image

# Configure Matplotlib to use an academic style (Serif font, similar to IEEE papers)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 14

def create_plate_comparison(path_mercosur, path_renavam, output_filename="plate_standards_comparison.png"):
    """
    Creates a vertical comparison figure of two license plates in an academic style.
    """
    
    # Check if files exist. If not, create temporary dummy images for demonstration.
    if not os.path.exists(path_mercosur) or not os.path.exists(path_renavam):
        print("Warning: Real image paths not found. Generating dummy images for demonstration...")
        img_mercosur = np.ones((200, 600, 3)) * [0.9, 0.9, 1.0]  # Light blue-ish
        img_renavam = np.ones((200, 600, 3)) * [0.8, 0.8, 0.8]   # Light gray
    else:
        # Load the real images using PIL to allow resizing
        img_mercosur_pil = Image.open(path_mercosur).convert('RGB')
        img_renavam_pil = Image.open(path_renavam).convert('RGB')

        # Define target dimensions (width, height) - roughly 3:1 aspect ratio like real plates
        target_size = (600, 200)

        # Handle PIL version differences for the resampling filter
        try:
            resample_filter = Image.Resampling.LANCZOS
        except AttributeError:
            resample_filter = Image.LANCZOS

        # Resize both to the exact same dimensions to align perfectly in the figure
        img_mercosur = np.array(img_mercosur_pil.resize(target_size, resample_filter))
        img_renavam = np.array(img_renavam_pil.resize(target_size, resample_filter))

    # Create a figure with 2 rows and 1 column
    # figsize=(6, 6) is a good proportion for a single-column IEEE figure
    fig, axes = plt.subplots(2, 1, figsize=(6, 5))

    # --- Plot Mercosur Plate ---
    axes[0].imshow(img_mercosur)
    # IEEE standard uses (a), (b), etc., for subfigures
    axes[0].set_title("(a) Mercosur Standard --- LLLNLNN", pad=10, loc='center')
    axes[0].axis('off') # Hide axes for a clean look

    # --- Plot RENAVAM Plate ---
    axes[1].imshow(img_renavam)
    axes[1].set_title("(b) Legacy Brazilian Standard (RENAVAM) --- LLLNNNN", pad=10, loc='center')
    axes[1].axis('off') # Hide axes

    # Adjust layout to prevent clipping of titles
    plt.tight_layout()

    # Save with 300 DPI (standard for academic print) and tight bounding box
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', transparent=False)
    print(f"Success! Figure saved as '{output_filename}' at 300 DPI.")

    # Show the plot on screen (optional)
    # plt.show()

def main():
    parser = argparse.ArgumentParser(
        description="Gera figura comparativa IEEE entre placa Mercosul e RENAVAM."
    )
    parser.add_argument(
        "--mercosur",
        type=Path,
        default=Path("placa-mercosul.png"),
        help="Caminho da imagem de placa Mercosul.",
    )
    parser.add_argument(
        "--renavam",
        type=Path,
        default=Path("placa-renavam.jpg"),
        help="Caminho da imagem de placa RENAVAM.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plate_standards_comparison.png"),
        help="Arquivo de saída (PNG, 300 DPI).",
    )
    args = parser.parse_args()
    create_plate_comparison(str(args.mercosur), str(args.renavam), str(args.output))


if __name__ == "__main__":
    main()