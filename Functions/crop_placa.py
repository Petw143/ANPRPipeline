import logging
import cv2
import numpy as np


def crop_placa(imagem_original, placa_bbox):
    """
    Realiza o corte (crop) da placa na imagem original com base nas coordenadas da bounding box.
    Aplica clamping seguro aos limites da imagem quando há leve extrapolação nas bordas.

    Args:
        imagem_original (np.array): Imagem original carregada com OpenCV.
        placa_bbox (list or np.array): Coordenadas [x1, y1, x2, y2].

    Returns:
        np.array: Imagem da placa cortada.
        None: Se a imagem for inválida ou a bounding box não tiver área dentro dos limites.
    """
    if imagem_original is None or imagem_original.size == 0:
        logging.warning("Imagem vazia fornecida para crop_placa.")
        return None

    x1, y1, x2, y2 = [int(coord) for coord in placa_bbox]

    shape = imagem_original.shape
    if len(shape) == 3:
        altura_img, largura_img, _ = shape
    elif len(shape) == 2:
        altura_img, largura_img = shape
    else:
        logging.warning(f"Formato de imagem inesperado em crop_placa: shape={shape}")
        return None

    if x1 >= x2 or y1 >= y2:
        logging.warning(f"Coordenadas invertidas ou vazias em crop_placa: {placa_bbox}")
        return None

    if x2 <= 0 or y2 <= 0 or x1 >= largura_img or y1 >= altura_img:
        logging.warning(
            f"Coordenadas da placa ({placa_bbox}) totalmente fora dos limites "
            f"({largura_img}x{altura_img})."
        )
        return None

    x1 = max(0, min(x1, largura_img))
    y1 = max(0, min(y1, altura_img))
    x2 = max(0, min(x2, largura_img))
    y2 = max(0, min(y2, altura_img))

    if x1 >= x2 or y1 >= y2:
        return None

    return imagem_original[y1:y2, x1:x2]

# --- Exemplo de Uso ---

# # Crie uma imagem de exemplo (uma imagem preta com um quadrado branco no meio)
# # Para simular uma imagem real carregada com OpenCV
# largura, altura = 640, 480
# img_dummy = np.zeros((altura, largura, 3), dtype=np.uint8) # Imagem preta (480x640)

# # Desenha um "carro" (um retângulo cinza)
# cv2.rectangle(img_dummy, (50, 50), (500, 400), (100, 100, 100), -1)

# # Desenha uma "placa" (um retângulo branco)
# cv2.rectangle(img_dummy, (150, 300), (350, 350), (255, 255, 255), -1)

# # Suponha que estas são as coordenadas da placa detectadas pelo YOLOv8
# placa_coords_exemplo = [150, 300, 350, 350]

# # Chame a função para cortar a placa
# placa_recortada = crop_placa(img_dummy, placa_coords_exemplo)

# if placa_recortada is not None:
#     # Salva a imagem cortada (ou faça inferência em outros modelos)
#     cv2.imwrite("placa_recortada_exemplo.jpg", placa_recortada)
#     print("Placa cortada salva como 'placa_recortada_exemplo.jpg'")

#     # Opcional: mostrar as imagens
#     # cv2.imshow("Imagem Original", img_dummy)
#     # cv2.imshow("Placa Cortada", placa_recortada)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
# else:
#     print("Não foi possível cortar a placa devido a coordenadas inválidas.")

# # Exemplo de coordenadas inválidas
# placa_coords_invalida_1 = [10, 10, 5, 5] # x1 > x2
# placa_recortada_invalida_1 = crop_placa(img_dummy, placa_coords_invalida_1) # Saída de erro

# placa_coords_invalida_2 = [10, 10, 700, 50] # Fora da largura da imagem (largura_img = 640)
# placa_recortada_invalida_2 = crop_placa(img_dummy, placa_coords_invalida_2) # Saída de erro