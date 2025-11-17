import json

def ordenar_deteccoes_por_x(json_string: str) -> str:
    """
    Ordena as detecções do YOLO com base na coordenada x1 da bounding box
    e retorna uma string com os nomes concatenados.

    Args:
        json_string: A string JSON retornada por r.to_json().

    Returns:
        Uma string com os nomes dos objetos ordenados da esquerda para a direita.
    """
    try:
        # 1. Converte a string JSON em uma lista de dicionários
        dados_deteccao = json.loads(json_string)

        # 2. Ordena a lista com base no valor de 'x1'
        # A chave de ordenação (key) acessa d['box']['x1'] para cada
        # dicionário 'd' na lista.
        deteccoes_ordenadas = sorted(dados_deteccao, key=lambda d: d["box"]["x1"])

        # 3. Extrai o 'name' de cada detecção ordenada e junta em uma string
        resultado_string = "".join([d["name"] for d in deteccoes_ordenadas])

        return resultado_string

    except json.JSONDecodeError as e:
        print(f"Erro ao processar o JSON: {e}")
        return "" # Retorna uma string vazia em caso de erro
    except KeyError as e:
        print(f"Erro: Chave não encontrada no JSON. Verifique o formato. Chave: {e}")
        return "" # Retorna uma string vazia