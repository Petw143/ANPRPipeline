"""
Pipeline completo de detecção e leitura de placas veiculares
Processa imagens e identifica placas do tipo Mercosul e Antigo
"""

import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
from Functions.is_placa_dentro_do_carro import is_placa_dentro_do_carro
from Functions.crop_placa import crop_placa
from Functions.ordenar_deteccoes_pox_x import ordenar_deteccoes_por_x
from Functions.validar_placa_mercosul import validar_placa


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
                    pasta_crops="crops_placas"):
    """
    Função principal do pipeline que orquestra todas as etapas
    
    Args:
        imagem_path: Caminho para a imagem a ser processada
        modelo_deteccao_path: Caminho para o modelo de detecção de placas
        modelo_classificacao_path: Caminho para o modelo de classificação
        modelo_piv_path: Caminho para o modelo de caracteres Mercosul
        modelo_renavam_path: Caminho para o modelo de caracteres Antigo
        salvar_crop: Se True, salva a imagem cropada da placa
        pasta_crops: Pasta onde salvar as imagens cropadas
        
    Returns:
        dict: Dicionário com todas as informações da placa processada
    """
    # Carregar imagem
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        raise ValueError(f"Erro ao carregar imagem: {imagem_path}")
    
    # Carregar modelos
    modelo_deteccao = YOLO(modelo_deteccao_path)
    modelo_classificacao = YOLO(modelo_classificacao_path)
    modelo_piv = YOLO(modelo_piv_path)
    modelo_renavam = YOLO(modelo_renavam_path)
    
    # Etapa 1: Detectar e validar placa
    imagem_placa, placa_bbox, carro_bbox, conf_deteccao = detectar_e_validar_placa(
        imagem, modelo_deteccao
    )
    
    # Etapa 2: Classificar tipo da placa
    tipo_placa, conf_classificacao = classificar_tipo_placa(
        imagem_placa, modelo_classificacao
    )
    
    # Etapa 3: Detectar e ler caracteres
    placa_string, valida, conf_caracteres = detectar_e_ler_caracteres(
        imagem_placa, tipo_placa, modelo_piv, modelo_renavam
    )
    
    # Salvar crop da placa se solicitado
    caminho_crop = None
    if salvar_crop:
        import os
        # Criar pasta se não existir
        os.makedirs(pasta_crops, exist_ok=True)
        
        # Nome do arquivo baseado na imagem original e timestamp
        nome_original = os.path.splitext(os.path.basename(imagem_path))[0]
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_crop = f"{nome_original}_crop_{timestamp_str}.jpg"
        caminho_crop = os.path.join(pasta_crops, nome_crop)
        
        # Salvar imagem
        cv2.imwrite(caminho_crop, imagem_placa)
    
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
        "crop_salvo": caminho_crop
    }
    
    return resultado
