import json
import logging


def _para_lista(valores):
    """Converte tensor PyTorch, ndarray NumPy ou sequência em lista Python."""
    if hasattr(valores, "cpu"):
        valores = valores.cpu()
    if hasattr(valores, "numpy"):
        valores = valores.numpy()
    if hasattr(valores, "tolist"):
        return valores.tolist()
    return list(valores)


def _ordenar_itens(itens, gap_vertical_minimo=14.0) -> str:
    """Ordena itens já normalizados por linha (1 ou 2 linhas) e coordenada X."""
    if not itens:
        return ""
    if len(itens) <= 1:
        return "".join(item["name"] for item in itens)

    agrupadas = _agrupar_em_duas_linhas(itens, gap_vertical_minimo=gap_vertical_minimo)
    if agrupadas is not None:
        ordenadas = agrupadas
    else:
        ordenadas = sorted(itens, key=lambda item: (item["x1"], item["cy"]))

    return "".join(item["name"] for item in ordenadas)


def _extrair_centros_caixas(deteccoes):
    """Retorna metadados úteis para ordenar as detecções por linha e coluna."""
    itens = []
    for det in deteccoes:
        box = det.get("box", {})
        x1 = float(box.get("x1", 0.0))
        y1 = float(box.get("y1", 0.0))
        x2 = float(box.get("x2", x1))
        y2 = float(box.get("y2", y1))
        itens.append(
            {
                "name": det.get("name", ""),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
                "altura": max(1.0, y2 - y1),
            }
        )
    return itens


def _agrupar_em_duas_linhas(itens, gap_vertical_minimo=14.0):
    """Agrupa as detecções em duas linhas usando clustering 1D no eixo Y.

    Retorna `None` quando os itens parecem pertencer a uma única linha.
    """
    if len(itens) < 2:
        return None

    cy_values = [item["cy"] for item in itens]
    alturas = sorted(item["altura"] for item in itens)
    altura_mediana = alturas[len(alturas) // 2]
    spread_y = max(cy_values) - min(cy_values)

    # Só tenta separar em linhas quando existe distância vertical suficiente.
    if spread_y <= max(gap_vertical_minimo, altura_mediana * 0.8):
        return None

    centro_1 = min(cy_values)
    centro_2 = max(cy_values)

    for _ in range(8):
        linha_1 = []
        linha_2 = []

        for item in itens:
            distancia_1 = abs(item["cy"] - centro_1)
            distancia_2 = abs(item["cy"] - centro_2)
            if distancia_1 <= distancia_2:
                linha_1.append(item)
            else:
                linha_2.append(item)

        if not linha_1 or not linha_2:
            return None

        novo_centro_1 = sum(item["cy"] for item in linha_1) / len(linha_1)
        novo_centro_2 = sum(item["cy"] for item in linha_2) / len(linha_2)

        if abs(novo_centro_1 - centro_1) < 0.01 and abs(novo_centro_2 - centro_2) < 0.01:
            break

        centro_1, centro_2 = novo_centro_1, novo_centro_2

    linha_1 = sorted(linha_1, key=lambda item: item["x1"])
    linha_2 = sorted(linha_2, key=lambda item: item["x1"])

    if abs(centro_1 - centro_2) <= max(gap_vertical_minimo, altura_mediana * 0.6):
        return None

    linha_superior, linha_inferior = (linha_1, linha_2) if centro_1 <= centro_2 else (linha_2, linha_1)
    return linha_superior + linha_inferior


def ordenar_caixas_ocr(boxes, names, gap_vertical_minimo: float = 14.0) -> str:
    """
    Ordena diretamente as caixas retornadas pelo YOLO (`results[0].boxes`)
    sem serializar/desserializar JSON no hot path do pipeline.
    """
    if boxes is None or len(boxes) == 0:
        return ""

    coords_list = _para_lista(boxes.xyxy)
    cls_list = _para_lista(boxes.cls)

    itens = []
    for coords, cls_val in zip(coords_list, cls_list):
        x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
        classe_id = int(cls_val)
        if isinstance(names, dict):
            nome = str(names.get(classe_id, ""))
        else:
            nome = str(names[classe_id]) if 0 <= classe_id < len(names) else ""
        itens.append(
            {
                "name": nome,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
                "altura": max(1.0, y2 - y1),
            }
        )

    return _ordenar_itens(itens, gap_vertical_minimo=gap_vertical_minimo)


def ordenar_deteccoes_por_x(json_string: str, gap_vertical_minimo: float = 14.0) -> str:
    """
    Ordena as detecções do YOLO por linha e coluna e retorna a string concatenada.

        Regra:
    - Placas de uma linha: esquerda para a direita.
        - Placas de duas linhas: primeiro a linha de cima, depois a de baixo,
            e dentro de cada linha da esquerda para a direita.
        - A separação entre linhas usa clustering 1D no eixo Y para tolerar
            pequenas inclinações e caixas com alturas levemente inconsistentes.

    Args:
        json_string: A string JSON retornada por r.to_json().

    Returns:
        Uma string com os nomes dos objetos ordenados na leitura correta.
    """
    try:
        dados_deteccao = json.loads(json_string)
        if not dados_deteccao:
            return ""

        itens = _extrair_centros_caixas(dados_deteccao)
        return _ordenar_itens(itens, gap_vertical_minimo=gap_vertical_minimo)

    except json.JSONDecodeError as e:
        logging.warning("Erro ao processar o JSON: %s", e)
        return ""
    except KeyError as e:
        logging.warning("Chave não encontrada no JSON. Verifique o formato. Chave: %s", e)
        return ""