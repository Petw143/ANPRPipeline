def is_placa_dentro_do_carro(carro_bbox, placa_bbox):
    """
    Verifica se a bounding box da placa está contida na bounding box do carro.

    Ambos os parâmetros devem estar no formato [x1, y1, x2, y2].

    Retorna:
        bool: True se a placa estiver dentro do carro, False caso contrário.
    """

    # Desempacota as coordenadas do carro
    x1_carro, y1_carro, x2_carro, y2_carro = carro_bbox

    # Desempacota as coordenadas da placa
    x1_placa, y1_placa, x2_placa, y2_placa = placa_bbox

    # A verificação lógica
    # 1. O 'x' inicial da placa deve ser maior ou igual ao 'x' inicial do carro.
    # 2. O 'y' inicial da placa deve ser maior ou igual ao 'y' inicial do carro.
    # 3. O 'x' final da placa deve ser menor ou igual ao 'x' final do carro.
    # 4. O 'y' final da placa deve ser menor ou igual ao 'y' final do carro.

    esta_dentro = (x1_placa >= x1_carro) and \
                  (y1_placa >= y1_carro) and \
                  (x2_placa <= x2_carro) and \
                  (y2_placa <= y2_carro)

    return esta_dentro