import cv2
import numpy as np # Geralmente já importado com cv2

def crop_placa(imagem_original, placa_bbox):
    """
    Realiza o corte (crop) da placa na imagem original com base nas coordenadas da bounding box.

    Args:
        imagem_original (np.array): A imagem original como um array NumPy (e.g., carregada com cv2.imread).
        placa_bbox (list or np.array): Uma lista ou array com as coordenadas da placa no formato [x1, y1, x2, y2].

    Returns:
        np.array: A imagem da placa cortada.
        None: Se as coordenadas forem inválidas (e.g., fora dos limites da imagem).
    """

    # Certifica-se que as coordenadas são inteiros
    x1, y1, x2, y2 = [int(coord) for coord in placa_bbox]

    # Verifica se as coordenadas são válidas e estão dentro dos limites da imagem
    altura_img, largura_img, _ = imagem_original.shape

    if not (0 <= x1 < largura_img and \
            0 <= y1 < altura_img and \
            0 < x2 <= largura_img and \
            0 < y2 <= altura_img and \
            x1 < x2 and y1 < y2):
        print(f"Erro: Coordenadas da placa ({placa_bbox}) estão fora dos limites da imagem "
              f"({largura_img}x{altura_img}) ou são inválidas (x1>=x2 ou y1>=y2).")
        return None

    # Realiza o corte (crop)
    # Lembre-se que o slicing é [y_inicio : y_fim, x_inicio : x_fim]
    placa_cortada = imagem_original[y1:y2, x1:x2]

    return placa_cortada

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