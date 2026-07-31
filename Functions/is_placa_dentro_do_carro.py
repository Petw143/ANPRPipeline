def _expandir_bbox(bbox, tolerancia_percentual):
    x1, y1, x2, y2 = bbox
    largura = x2 - x1
    altura = y2 - y1
    margem_x = largura * tolerancia_percentual
    margem_y = altura * tolerancia_percentual
    return x1 - margem_x, y1 - margem_y, x2 + margem_x, y2 + margem_y


def _area_bbox(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _intersecao_bbox(bbox_a, bbox_b):
    x1_a, y1_a, x2_a, y2_a = bbox_a
    x1_b, y1_b, x2_b, y2_b = bbox_b

    x1 = max(x1_a, x1_b)
    y1 = max(y1_a, y1_b)
    x2 = min(x2_a, x2_b)
    y2 = min(y2_a, y2_b)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    return (x2 - x1) * (y2 - y1)


def calcular_score_compatibilidade(carro_bbox, placa_bbox, tolerancia_percentual=0.05):
    """
    Calcula um score simples de compatibilidade entre carro e placa.

    O score combina:
        - sobreposição entre a placa e a bbox expandida do carro;
        - distância entre os centros;
        - centro da placa dentro da bbox expandida do carro.
    """
    carro_bbox = _expandir_bbox(carro_bbox, tolerancia_percentual)

    x1_carro, y1_carro, x2_carro, y2_carro = carro_bbox
    x1_placa, y1_placa, x2_placa, y2_placa = placa_bbox

    area_placa = _area_bbox(placa_bbox)
    if area_placa <= 0:
        return 0.0

    intersecao = _intersecao_bbox(carro_bbox, placa_bbox)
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
        (centro_placa_x >= x1_carro) and
        (centro_placa_x <= x2_carro) and
        (centro_placa_y >= y1_carro) and
        (centro_placa_y <= y2_carro)
    )
    score_centro = 1.0 if centro_dentro else 0.0

    score = (
        0.55 * score_sobreposicao +
        0.30 * score_distancia +
        0.15 * score_centro
    )

    return round(score, 3)


def is_placa_dentro_do_carro(carro_bbox, placa_bbox, tolerancia_percentual=0.0, limiar_score=0.35):
    """
    Verifica se a bounding box da placa está contida na bounding box do carro.

    Ambos os parâmetros devem estar no formato [x1, y1, x2, y2].

    Retorna:
        bool: True se a placa estiver dentro do carro, False caso contrário.

    Args adicionais:
        tolerancia_percentual (float): Folga percentual aplicada na bbox do carro.
            Ex.: 0.05 expande a largura e altura em 5% para cada lado.
    """

    # Desempacota as coordenadas do carro
    x1_carro, y1_carro, x2_carro, y2_carro = carro_bbox

    # Desempacota as coordenadas da placa
    x1_placa, y1_placa, x2_placa, y2_placa = placa_bbox

    score = calcular_score_compatibilidade(carro_bbox, placa_bbox, tolerancia_percentual=tolerancia_percentual)
    return score >= limiar_score