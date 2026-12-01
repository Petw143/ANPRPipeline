import re


def normalizar_padrao_placa(padrao: str) -> str:
    """Normaliza o identificador do padrão de placa ('renavam' -> 'antigo', 'piv' -> 'mercosul')."""
    if not isinstance(padrao, str):
        return ""
    padrao_limpo = padrao.strip().lower()
    if padrao_limpo in {"antigo", "renavam"}:
        return "antigo"
    if padrao_limpo in {"mercosul", "piv"}:
        return "mercosul"
    return padrao_limpo


def validar_placa(placa_string: str, padrao: str = "mercosul"):
    """
    Valida uma string contra o padrão de placas Mercosul (PIV)
    ou o padrão brasileiro antigo (Renavam).

    Args:
        placa_string: A string de 7 caracteres a ser validada.
        padrao: O tipo de validação:
            - "mercosul" (padrão): LLLNLNN
            - "antigo": LLLNNNN
            - "ambos": Valida qualquer um dos dois padrões.

    Returns:
        A string normalizada (maiúscula) se for válida,
        ou False se não for válida.
    """
    placa_normalizada = placa_string.upper()
    padrao = normalizar_padrao_placa(padrao)

    pattern_mercosul = r"^[A-Z]{3}\d[A-Z]\d{2}$"
    pattern_antigo = r"^[A-Z]{3}\d{4}$"
    pattern_ambos = r"^([A-Z]{3}\d[A-Z]\d{2}|[A-Z]{3}\d{4})$"

    if padrao == "mercosul":
        pattern = pattern_mercosul
    elif padrao == "antigo":
        pattern = pattern_antigo
    elif padrao == "ambos":
        pattern = pattern_ambos
    else:
        print(f"Erro: Parâmetro 'padrao' inválido. Use 'mercosul', 'antigo' ou 'ambos'.")
        return False

    match_obj = re.fullmatch(pattern, placa_normalizada)

    if match_obj:
        return placa_normalizada
    else:
        return False


# --- NOVO: correção de confusões de OCR baseada no padrão esperado ---

# Esquema de cada posição (0-indexed): 'L' = letra esperada, 'N' = número esperado
ESQUEMAS = {
    "mercosul": "LLLNLNN",  # ex: ABC1D23
    "antigo": "LLLNNNN",    # ex: ABC1234
}

# Confusões clássicas de OCR: dígito que se parece com uma letra
DIGITO_PARA_LETRA = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

# Confusões inversas: letra que se parece com um dígito
# (gerado a partir do dicionário acima, já que a confusão é simétrica
# na grande maioria dos casos)
LETRA_PARA_DIGITO = {letra: digito for digito, letra in DIGITO_PARA_LETRA.items()}


def corrigir_placa(placa_string: str, padrao: str = "mercosul"):
    """
    Recebe uma string de placa possivelmente mal lida pelo OCR e tenta
    corrigi-la caractere a caractere, usando o esquema de posições
    (letra/número) do padrão informado.

    A lógica é: se a posição N deveria ser uma LETRA mas o caractere lido
    é um DÍGITO (ou vice-versa), tenta substituir pelo caractere mais
    parecido visualmente (0<->O, 1<->I, 5<->S, etc.).

    Args:
        placa_string: string de 7 caracteres, como veio do OCR.
        padrao: "mercosul", "antigo" ou "ambos" (tenta os dois esquemas
                e retorna o primeiro que resultar em placa válida).

    Returns:
        A placa corrigida (normalizada e validada pelo regex do padrão) se a
        correção funcionou, ou False se, mesmo após as substituições, a
        placa não bater com o padrão esperado.
    """
    placa_normalizada = placa_string.upper()
    padrao = normalizar_padrao_placa(padrao)

    if padrao == "ambos":
        for p in ("mercosul", "antigo"):
            resultado = corrigir_placa(placa_normalizada, p)
            if resultado is not False:
                return resultado
        return False

    if padrao not in ESQUEMAS:
        print(f"Erro: Parâmetro 'padrao' inválido. Use 'mercosul', 'antigo' ou 'ambos'.")
        return False

    esquema = ESQUEMAS[padrao]

    if len(placa_normalizada) != len(esquema):
        # Não dá pra corrigir posição a posição se o tamanho já está errado
        return False

    caracteres = list(placa_normalizada)

    for i, tipo_esperado in enumerate(esquema):
        char = caracteres[i]

        if tipo_esperado == "L" and not char.isalpha():
            # Esperava letra, veio número -> tenta trocar pelo parecido
            if char in DIGITO_PARA_LETRA:
                caracteres[i] = DIGITO_PARA_LETRA[char]

        elif tipo_esperado == "N" and not char.isdigit():
            # Esperava número, veio letra -> tenta trocar pelo parecido
            if char in LETRA_PARA_DIGITO:
                caracteres[i] = LETRA_PARA_DIGITO[char]

    placa_corrigida = "".join(caracteres)

    # Só retorna algo se, depois da correção, a placa bater com o regex do padrão
    return validar_placa(placa_corrigida, padrao=padrao)


# --- Exemplo de uso ---
if __name__ == "__main__":
    testes = [
        ("0X18882", "antigo"),     # esperado: OXI8882
        ("0X18882", "mercosul"),   # não bate com o esquema LLLNLNN, mostra o que rola
        ("PHW7G07", "mercosul"),   # já válida, não deveria mudar nada
        ("ABC1234", "antigo"),     # já válida
        ("4B05678", "antigo"),     # esperado: ABO5678
        ("AB5123O", "mercosul"),   # letra O no lugar de número -> devia virar 0
    ]

    for placa, padrao in testes:
        resultado = corrigir_placa(placa, padrao)
        if resultado:
            print(f"'{placa}' (padrao={padrao}) -> '{resultado}' [VÁLIDA]")
        else:
            print(f"'{placa}' (padrao={padrao}) -> False [NÃO FOI POSSÍVEL VALIDAR]")