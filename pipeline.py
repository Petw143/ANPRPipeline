"""
Pipeline completo de detecção e leitura de placas veiculares
Processa imagens e identifica placas do tipo Mercosul e Antigo
"""

import cv2
import numpy as np
import logging
from datetime import datetime
from Functions.is_placa_dentro_do_carro import is_placa_dentro_do_carro
from Functions.crop_placa import crop_placa
from Functions.ordenar_deteccoes_pox_x import ordenar_deteccoes_por_x
from Functions.validar_placa_mercosul import validar_placa
from Functions.cache_modelos import carregar_modelo_com_cache
from Functions.validar_placa_tolerancia import validar_com_tolerancia
from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
from Functions.corrigir_perspectiva import corrigir_perspectiva_placa

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class PlacaForaDoCarroException(Exception):
    """Exceção lançada quando a placa não está dentro do carro"""
    pass


def detectar_e_validar_placa(imagem, modelo_deteccao):
    """
    Etapa 1: Detecta placa e carro, valida posição e retorna crop da placa
    
    Args:
        imagem: Imagem original (numpy array)
        modelo_deteccao: Modelo YOLO de detecção carregado
        
    Returns:
        tuple: (imagem_placa_cropada, placa_bbox, carro_bbox, confianca_placa)
        
    Raises:
        PlacaForaDoCarroException: Se a placa não estiver dentro do carro
        ValueError: Se placa ou carro não forem detectados
    """
    # Inferência do modelo de detecção
    results = modelo_deteccao(imagem, verbose=False)
    
    # Extrair detecções
    deteccoes = results[0].boxes
    
    placa_bbox = None
    carro_bbox = None
    confianca_placa = 0.0
    
    # Procurar por placa e carro nas detecções
    for i, box in enumerate(deteccoes):
        classe_id = int(box.cls[0])
        classe_nome = results[0].names[classe_id].lower()
        coords = box.xyxy[0].cpu().numpy()
        confianca = float(box.conf[0])
        
        if 'placa' in classe_nome or 'plate' in classe_nome:
            placa_bbox = coords
            confianca_placa = confianca
        elif 'car' in classe_nome or 'carro' in classe_nome:
            carro_bbox = coords
    
    # Validações
    if placa_bbox is None:
        raise ValueError("Nenhuma placa foi detectada na imagem")
    
    if carro_bbox is None:
        raise ValueError("Nenhum carro foi detectado na imagem")
    
    # Validar se a placa está dentro do carro
    if not is_placa_dentro_do_carro(carro_bbox, placa_bbox):
        raise PlacaForaDoCarroException("A placa detectada não está dentro do carro")
    
    # Fazer o crop da placa
    imagem_placa = crop_placa(imagem, placa_bbox)
    
    if imagem_placa is None:
        raise ValueError("Erro ao recortar a placa da imagem")
    
    return imagem_placa, placa_bbox, carro_bbox, confianca_placa


def classificar_tipo_placa(imagem_placa, modelo_classificacao):
    """
    Etapa 2: Classifica a placa como 'mercosul' ou 'antigo'
    
    Args:
        imagem_placa: Imagem cropada da placa (numpy array)
        modelo_classificacao: Modelo YOLO de classificação carregado
        
    Returns:
        tuple: (tipo_placa, confianca_classificacao)
        tipo_placa será 'mercosul' ou 'antigo'
    """
    # Inferência do modelo de classificação
    results = modelo_classificacao(imagem_placa, verbose=False)
    
    # Obter classe prevista
    top1_idx = results[0].probs.top1
    tipo_placa = results[0].names[top1_idx]
    confianca = float(results[0].probs.top1conf)
    
    return tipo_placa, confianca


def detectar_e_ler_caracteres(imagem_placa, tipo_placa, modelo_piv, modelo_renavam):
    """
    Etapa 3: Detecta caracteres, ordena e valida com regex
    
    Args:
        imagem_placa: Imagem cropada da placa (numpy array)
        tipo_placa: String 'mercosul' ou 'antigo'
        modelo_piv: Modelo YOLO para caracteres Mercosul (PIV)
        modelo_renavam: Modelo YOLO para caracteres Antigo (RENAVAM)
        
    Returns:
        tuple: (placa_string, valida, confianca_media_caracteres)
    """
    # Selecionar modelo baseado no tipo de placa
    if tipo_placa == "antigo":
        modelo_caracteres = modelo_renavam
        padrao_validacao = "antigo"
    else:  # mercosul
        modelo_caracteres = modelo_piv
        padrao_validacao = "mercosul"
    
    # Inferência do modelo de detecção de caracteres
    results = modelo_caracteres(imagem_placa, verbose=True)
    
    # Converter para JSON
    json_deteccoes = results[0].to_json()
    
    # Ordenar caracteres por coordenada X
    placa_string = ordenar_deteccoes_por_x(json_deteccoes)
    
    # Validar com regex
    valida = validar_placa(placa_string, padrao=padrao_validacao)
    
    # Calcular confiança média dos caracteres
    if len(results[0].boxes) > 0:
        confiancias = [float(box.conf[0]) for box in results[0].boxes]
        confianca_media = sum(confiancias) / len(confiancias)
    else:
        confianca_media = 0.0
    
    return placa_string, valida, confianca_media


def processar_placa(imagem_path, 
                    modelo_deteccao_path="Models/number_plate_detection/number_plate_detection.pt",
                    modelo_classificacao_path="Models/renavam_piv_classification/renavam_piv_classification.pt",
                    modelo_piv_path="Models/piv_characters_detection/best_piv_model.pt",
                    modelo_renavam_path="Models/renavam_characters_detection/renavam_characters_detection.pt",
                    salvar_crop=False,
                    pasta_crops="crops_placas",
                    debug_preprocessamento=False,
                    pasta_debug="crops_debug"):
    """
    Função principal do pipeline que orquestra todas as etapas
    
    Args:
        imagem_path: Caminho para a imagem a ser processada
        modelo_deteccao_path: Caminho para o modelo de detecção de placas
        modelo_classificacao_path: Caminho para o modelo de classificação
        modelo_piv_path: Caminho para o modelo de caracteres Mercosul
        modelo_renavam_path: Caminho para o modelo de caracteres Antigo
        salvar_crop: Se True, salva a imagem cropada da placa original
        pasta_crops: Pasta onde salvar as imagens cropadas originais
        debug_preprocessamento: Se True, salva imagem pré-processada para debug
        pasta_debug: Pasta onde salvar as imagens pré-processadas
        
    Returns:
        dict: Dicionário com todas as informações da placa processada
    """
    # Carregar imagem
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        raise ValueError(f"Erro ao carregar imagem: {imagem_path}")
    
    # Carregar modelos COM CACHE (só carrega na primeira vez!)
    modelo_deteccao = carregar_modelo_com_cache(modelo_deteccao_path, task='detect')
    modelo_classificacao = carregar_modelo_com_cache(modelo_classificacao_path, task='classify')
    modelo_piv = carregar_modelo_com_cache(modelo_piv_path, task='detect')
    modelo_renavam = carregar_modelo_com_cache(modelo_renavam_path, task='detect')
    
    # Etapa 1: Detectar e validar placa
    imagem_placa, placa_bbox, carro_bbox, conf_deteccao = detectar_e_validar_placa(
        imagem, modelo_deteccao
    )
    
    # Salvar crop original (antes do pré-processamento) se solicitado
    if salvar_crop:
        import os
        os.makedirs(pasta_crops, exist_ok=True)
        nome_original = os.path.splitext(os.path.basename(imagem_path))[0]
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_crop_original = f"{nome_original}_crop_original_{timestamp_str}.jpg"
        caminho_crop_original = os.path.join(pasta_crops, nome_crop_original)
        cv2.imwrite(caminho_crop_original, imagem_placa)
    
    # Etapa 1.5: Correção de perspectiva CONDICIONAL (só se necessário)
    imagem_placa_processada = corrigir_perspectiva_placa(
        imagem_placa, 
        aplicar_sempre=False,  # ✅ Só aplica se placa estiver inclinada
        threshold_angulo=3.0,  # Ângulo mínimo de 3° para aplicar correção
        debug=False
    )
    
    # Etapa 1.6: Aplicar melhorias de qualidade CONDICIONAIS (só se necessário)
    imagem_placa_processada = aplicar_melhorias_condicionais(imagem_placa_processada, conf_deteccao)
    
    # Salvar imagem pré-processada para debug se solicitado
    caminho_debug = None
    if debug_preprocessamento:
        import os
        os.makedirs(pasta_debug, exist_ok=True)
        nome_original = os.path.splitext(os.path.basename(imagem_path))[0]
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_debug = f"{nome_original}_preprocessed_{timestamp_str}.jpg"
        caminho_debug = os.path.join(pasta_debug, nome_debug)
        cv2.imwrite(caminho_debug, imagem_placa_processada)
        logging.info(f"Imagem pré-processada salva: {caminho_debug}")
    
    # Etapa 2: Classificar tipo da placa (usando imagem pré-processada)
    tipo_placa, conf_classificacao = classificar_tipo_placa(
        imagem_placa_processada, modelo_classificacao
    )
    
    # Etapa 3: Detectar e ler caracteres (usando imagem pré-processada)
    placa_string, valida, conf_caracteres = detectar_e_ler_caracteres(
        imagem_placa_processada, tipo_placa, modelo_piv, modelo_renavam
    )
    
    # Etapa 3.5: Validar com tolerância (APENAS para métricas, não altera resultado)
    placa_original, foi_corrigida, placa_sugerida = validar_com_tolerancia(
        placa_string, padrao=tipo_placa
    )
    # Nota: Mesmo se foi_corrigida=True, NÃO aceitamos a placa_sugerida em produção!
    # Isso é apenas para logging e análise de erros do modelo
    
    # Montar resultado completo
    resultado = {
        "placa": placa_string,
        "tipo": tipo_placa,
        "valida": valida,
        "confianca": {
            "deteccao_placa": round(conf_deteccao, 3),
            "classificacao": round(conf_classificacao, 3),
            "caracteres_media": round(conf_caracteres, 3)
        },
        "coordenadas": {
            "placa_bbox": placa_bbox.tolist(),
            "carro_bbox": carro_bbox.tolist()
        },
        "caracteres_detectados": len(placa_string),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "crop_salvo": caminho_crop_original if salvar_crop else None,
        "debug_preprocessado": caminho_debug if debug_preprocessamento else None
    }
    
    return resultado
