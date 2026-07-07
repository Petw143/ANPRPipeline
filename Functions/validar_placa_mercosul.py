import re

def validar_placa(placa_string: str, padrao: str = "mercosul"):
    """
    Valida uma string contra o padrão de placas Mercosul (PIV) 
    ou o padrão brasileiro antigo (Renavam).

    Args:
        placa_string: A string de 7 caracteres a ser validada.
        padrao: O tipo de validação:
            - "mercosul" (padrão): LLLNLNN (carro) ou LLLNLNN (moto, duas linhas)
            - "antigo": LLLNNNN
            - "ambos": Valida qualquer um dos dois padrões.

    Returns:
        A string normalizada (maiúscula) se for válida,
        ou False se não for válida.
    """
    
    # 1. Normaliza a string para maiúsculas
    placa_normalizada = placa_string.upper()
    
    # 2. Define os padrões regex

    # Mercosul:
    #  - Carro:  LLLNLNN  (ex: ABC1D23) -> 3 letras, 1 número, 1 letra, 2 números
    #  - Moto:   LLLNLNN  em duas linhas (LLL em cima, NLNN embaixo)
    #            Exemplo visual: ABC / 1D23
    # A validação é por sequência lógica, não por posição visual; a ordem visual
    # dos caracteres precisa ser produzida antes por `ordenar_deteccoes_por_x()`.
    pattern_mercosul = r"^[A-Z]{3}\d[A-Z]\d{2}$"

    # Antigo: LLLNNNN (ex: ABC1234)
    pattern_antigo = r"^[A-Z]{3}\d{4}$"
    
    # Ambos: (Padrão Mercosul) OU (Padrão Antigo)
    # Usamos o core de cada padrão dentro de um grupo de alternância
    pattern_ambos = r"^([A-Z]{3}\d[A-Z]\d{2}|[A-Z]{3}\d{4})$"

    # 3. Escolhe o padrão com base no parâmetro
    if padrao == "mercosul":
        pattern = pattern_mercosul
    elif padrao == "antigo":
        pattern = pattern_antigo
    elif padrao == "ambos":
        pattern = pattern_ambos
    else:
        # Se um parâmetro inválido for passado
        print(f"Erro: Parâmetro 'padrao' inválido. Use 'mercosul', 'antigo' ou 'ambos'.")
        return False
        
    # 4. Tenta fazer a correspondência completa da string
    match_obj = re.fullmatch(pattern, placa_normalizada)
    
    # 5. Retorna o resultado
    if match_obj:
        return placa_normalizada
    else:
        return False

# # --- Exemplo de Uso ---

# placa_m_carro = "PHW7G07"
# placa_m_moto = "PHW7GO7" # LLLNLLN
# placa_a_renavam = "ABC1234"
# placa_invalida = "AB12C34"

# print("--- Testando 'mercosul' (padrão) ---")
# print(f"'{placa_m_carro}' -> {validar_placa(placa_m_carro)}")
# print(f"'{placa_m_moto}' -> {validar_placa(placa_m_moto)}")
# print(f"'{placa_a_renavam}' -> {validar_placa(placa_a_renavam)}")
# print(f"'{placa_invalida}' -> {validar_placa(placa_invalida)}")

# print("\n--- Testando 'antigo' ---")
# print(f"'{placa_m_carro}' -> {validar_placa(placa_m_carro, padrao='antigo')}")
# print(f"'{placa_m_moto}' -> {validar_placa(placa_m_moto, padrao='antigo')}")
# print(f"'{placa_a_renavam}' -> {validar_placa(placa_a_renavam, padrao='antigo')}")
# print(f"'{placa_invalida}' -> {validar_placa(placa_invalida, padrao='antigo')}")

# print("\n--- Testando 'ambos' ---")
# print(f"'{placa_m_carro}' -> {validar_placa(placa_m_carro, padrao='ambos')}")
# print(f"'{placa_m_moto}' -> {validar_placa(placa_m_moto, padrao='ambos')}")
# print(f"'{placa_a_renavam}' -> {validar_placa(placa_a_renavam, padrao='ambos')}")
# print(f"'{placa_invalida}' -> {validar_placa(placa_invalida, padrao='ambos')}")