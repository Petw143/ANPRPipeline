"""
Validação de placas com tolerância a erros comuns de OCR
ATENÇÃO: Esta função é APENAS para logging/métricas, NÃO para aceitar placas!
"""

import logging
from Functions.validar_placa_mercosul import normalizar_padrao_placa, validar_placa


def validar_com_tolerancia(placa_string, padrao="mercosul"):
    """
    Tenta corrigir confusões comuns de OCR (0↔O, 1↔I, 5↔S, 8↔B) e valida.
    ATENÇÃO: Esta função é APENAS para logging/métricas, NÃO para aceitar placas!
    
    Em produção, se a placa não passar no regex exato, ela deve ser rejeitada.
    Esta função apenas identifica se o erro foi "quase acerto" para análise.
    
    Args:
        placa_string (str): String da placa lida pelo OCR
        padrao (str): 'mercosul' ou 'antigo'
        
    Returns:
        tuple: (placa_original, foi_corrigida, placa_sugerida)
            - placa_original: String original do OCR
            - foi_corrigida: True se encontrou correção possível
            - placa_sugerida: String corrigida (ou None se não corrigiu)
    
    Example:
        >>> placa, corrigida, sugerida = validar_com_tolerancia("ABC1O34")
        >>> # Se corrigida=True, você vê no log mas a placa continua inválida
        >>> # Útil para identificar que o modelo confundiu O com 0
    """
    # Validar original primeiro
    padrao = normalizar_padrao_placa(padrao)
    if validar_placa(placa_string, padrao):
        return (placa_string, False, None)
    
    # Mapa de substituições comuns em OCR
    substituicoes = {
        '0': 'O', 'O': '0',  # Zero vs letra O
        '1': 'I', 'I': '1',  # Um vs letra I
        '5': 'S', 'S': '5',  # Cinco vs letra S
        '8': 'B', 'B': '8',  # Oito vs letra B
        'Q': '0',            # Q confundido com 0
        'D': '0',            # D confundido com 0
        'Z': '2',            # Z confundido com 2
        '6': 'G', 'G': '6',  # Seis vs letra G
    }
    
    # Tentar corrigir cada caractere
    for i, char in enumerate(placa_string):
        if char in substituicoes:
            placa_corrigida = list(placa_string)
            placa_corrigida[i] = substituicoes[char]
            placa_corrigida = ''.join(placa_corrigida)
            
            if validar_placa(placa_corrigida, padrao):
                # Encontrou uma correção válida - logar para análise
                logging.warning(
                    f"🔍 OCR confundiu caracteres: '{placa_string}' → '{placa_corrigida}' "
                    f"(posição {i}: {char}→{substituicoes[char]})"
                )
                return (placa_string, True, placa_corrigida)
    
    # Não conseguiu corrigir
    return (placa_string, False, None)


def analisar_erro_ocr(placa_lida, placa_esperada):
    """
    Analisa a diferença entre a placa lida e a esperada (para dataset anotado)
    Útil para identificar padrões de erro do modelo
    
    Args:
        placa_lida (str): String lida pelo OCR
        placa_esperada (str): String correta (ground truth)
        
    Returns:
        dict: Análise dos erros encontrados
    
    Example:
        >>> analise = analisar_erro_ocr("ABC1O34", "ABC1034")
        >>> print(analise)
        {'erros': [{'posicao': 5, 'lido': 'O', 'esperado': '0', 'tipo': 'confusao_similar'}]}
    """
    if len(placa_lida) != len(placa_esperada):
        return {
            'erros': [{'tipo': 'tamanho_diferente', 'lida': len(placa_lida), 'esperada': len(placa_esperada)}]
        }
    
    erros = []
    for i, (char_lido, char_esperado) in enumerate(zip(placa_lida, placa_esperada)):
        if char_lido != char_esperado:
            # Verificar se é confusão de caracteres similares
            pares_similares = [
                ('0', 'O'), ('1', 'I'), ('5', 'S'), ('8', 'B'),
                ('6', 'G'), ('2', 'Z'), ('Q', '0'), ('D', '0')
            ]
            
            tipo_erro = 'erro_aleatorio'
            for par in pares_similares:
                if (char_lido, char_esperado) in [par, par[::-1]]:
                    tipo_erro = 'confusao_similar'
                    break
            
            erros.append({
                'posicao': i,
                'lido': char_lido,
                'esperado': char_esperado,
                'tipo': tipo_erro
            })
    
    return {'erros': erros, 'total_erros': len(erros)}
