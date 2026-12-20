"""
Pipeline completo de detecção e leitura de placas veiculares
Processa imagens e identifica placas do tipo Mercosul e Antigo
"""

import cv2
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from Functions.is_placa_dentro_do_carro import calcular_score_compatibilidade
from Functions.crop_placa import crop_placa
from Functions.ordenar_deteccoes_por_x import ordenar_caixas_ocr
from Functions.validar_placa_mercosul import corrigir_placa
from Functions.cache_modelos import carregar_modelo_com_cache
from Functions.validar_placa_tolerancia import validar_com_tolerancia
from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
from Functions.corrigir_perspectiva import corrigir_perspectiva_placa
from Functions.classificar_placa_por_cor import classificar_placa_por_cor

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

FORMATOS_MODELO_MAPA = {
    "pt": ".pt",
    ".pt": ".pt",
    "onnx": ".onnx",
    ".onnx": ".onnx",
    "engine": ".engine",
    ".engine": ".engine",
    "tensorrt": ".engine",
    "ncnn": "_ncnn_model",
    "_ncnn_model": "_ncnn_model",
}

IMGSZ_PADRAO_DETECCAO = 640
IMGSZ_PADRAO_CLASSIFICACAO = 320
IMGSZ_PADRAO_OCR = 640


def _validar_imgsz(imgsz, nome_parametro):
    """
    Valida que o parâmetro `imgsz` é `None` ou um inteiro positivo estrito.
    """
    if imgsz is None:
        return None
    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError(
            f"{nome_parametro} deve ser um inteiro positivo (recebido: {imgsz!r})."
        )
    return int(imgsz)


def normalizar_formato_modelo(formato_modelo):
    """
    Normaliza o identificador de formato de modelo para o sufixo esperado pelo runtime
    ('.pt', '.onnx', '.engine' ou '_ncnn_model'). Retorna None se não informado.
    """
    if formato_modelo is None:
        return None
    chave = str(formato_modelo).strip().lower()
    if chave not in FORMATOS_MODELO_MAPA:
        opcoes = ", ".join(sorted(FORMATOS_MODELO_MAPA))
        raise ValueError(
            f"Formato de modelo inválido '{formato_modelo}'. Opções válidas: {opcoes}."
        )
    return FORMATOS_MODELO_MAPA[chave]


def resolver_caminho_modelo_formato(caminho_modelo, formato_modelo=None):
    """
    Converte o caminho de um modelo (ex.: '.../detection.pt') para o sufixo de
    formato desejado, preservando o diretório pai.
    """
    if formato_modelo is None:
        return str(caminho_modelo)

    sufixo_alvo = normalizar_formato_modelo(formato_modelo)
    caminho = Path(str(caminho_modelo))
    nome = caminho.name

    for sufixo_conhecido in ("_ncnn_model", ".pt", ".onnx", ".engine"):
        if nome.lower().endswith(sufixo_conhecido):
            stem_base = nome[: len(nome) - len(sufixo_conhecido)]
            return str(caminho.parent / f"{stem_base}{sufixo_alvo}")

    return str(caminho.parent / f"{caminho.stem}{sufixo_alvo}")


class PlacaForaDoCarroException(Exception):
    """Exceção lançada quando a placa não está dentro do carro"""
    pass


def _anotar_imagem_com_texto(imagem, linhas_texto):
    if imagem is None or imagem.size == 0:
        return imagem

    linhas = [str(l).strip() for l in (linhas_texto or []) if str(l).strip()]
    if not linhas:
        return imagem

    h, w = imagem.shape[:2]
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    espessura = 1
    escala = max(0.45, min(0.85, w / 700.0))

    tamanhos = [cv2.getTextSize(linha, fonte, escala, espessura) for linha in linhas]
    altura_texto = max(t[0][1] for t in tamanhos)
    baseline = max(t[1] for t in tamanhos)
    padding = max(6, int(altura_texto * 0.6))
    altura_linha = altura_texto + baseline + padding
    altura_cabecalho = padding + (altura_linha * len(linhas))

    img_out = cv2.copyMakeBorder(
        imagem,
        top=altura_cabecalho,
        bottom=0,
        left=0,
        right=0,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    y = padding + altura_texto
    for linha in linhas:
        cv2.putText(img_out, linha, (padding, y), fonte, escala, (255, 255, 255), espessura, cv2.LINE_AA)
        y += altura_linha

    return img_out


def detectar_e_validar_placa(imagem, modelo_deteccao, indice_saida=None, salvar_resultados=True, device=None, imgsz=None):
    """
    Etapa 1: Detecta placa e carro, valida posição e retorna crop da placa
    
    Args:
        imagem: Imagem original (numpy array)
        modelo_deteccao: Modelo YOLO de detecção carregado
        indice_saida: Índice numérico usado para nomear a pasta de saída do YOLO
        device: Dispositivo opcional de inferência (ex.: 'cpu', '0')
        imgsz: Resolução de entrada opcional para a detecção
    Returns:
        tuple: (imagem_placa_cropada, placa_bbox, carro_bbox, confianca_placa)
        
    Raises:
        PlacaForaDoCarroException: Se a placa não estiver dentro do carro
        ValueError: Se placa ou carro não forem detectados
    """
    imgsz_validado = _validar_imgsz(imgsz, "imgsz")

    # Inferência do modelo de detecção
    nome_saida_placa_carro = f"{indice_saida}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}" if indice_saida is not None else f"predict_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    kwargs_inferencia = {
        "verbose": False,
        "save_crop": salvar_resultados,
        "show_conf": True,
        "show_boxes": True,
        "show_labels": True,
        "save_txt": salvar_resultados,
        "save": salvar_resultados,
        "project": "runs/detect/placa_carro",
        "name": nome_saida_placa_carro,
        "exist_ok": False,
    }
    if device is not None:
        kwargs_inferencia["device"] = device
    if imgsz_validado is not None:
        kwargs_inferencia["imgsz"] = imgsz_validado
    results = modelo_deteccao(imagem, **kwargs_inferencia)
    # Extrair detecções
    deteccoes = results[0].boxes

    carros = []
    placas = []

    # Procurar por placa e carro nas detecções
    for i, box in enumerate(deteccoes):
        classe_id = int(box.cls[0])
        classe_nome = results[0].names[classe_id].lower()
        coords = box.xyxy[0].cpu().numpy()
        confianca = float(box.conf[0])

        if 'placa' in classe_nome or 'plate' in classe_nome:
            placas.append((confianca, coords))
        elif 'car' in classe_nome or 'carro' in classe_nome:
            carros.append((confianca, coords))

    placa_bbox = None
    carro_bbox = None
    confianca_placa = 0.0
    score_compatibilidade = 0.0

    if placas and carros:
        melhor_par = None
        melhor_score = -1.0

        for confianca_carro, carro in carros:
            for confianca_placa_cand, placa in placas:
                score_geom = calcular_score_compatibilidade(carro, placa, tolerancia_percentual=0.05)
                score_total = score_geom + (0.01 * confianca_carro) + (0.01 * confianca_placa_cand)

                if score_total > melhor_score:
                    melhor_score = score_total
                    melhor_par = (confianca_placa_cand, placa, carro, score_geom)

        if melhor_par is not None:
            confianca_placa, placa_bbox, carro_bbox, score_compatibilidade = melhor_par
    
    # Validações
    if placa_bbox is None:
        raise ValueError("Nenhuma placa foi detectada na imagem")
    
    if carro_bbox is None:
        raise ValueError("Nenhum carro foi detectado na imagem")
    
    # Validar se a placa está dentro do carro
    if score_compatibilidade == 0.0:
        score_compatibilidade = calcular_score_compatibilidade(carro_bbox, placa_bbox, tolerancia_percentual=0.05)

    if score_compatibilidade < 0.35:
        raise PlacaForaDoCarroException("A placa detectada não está dentro do carro")
    
    # Fazer o crop da placa
    imagem_placa = crop_placa(imagem, placa_bbox)
    
    if imagem_placa is None:
        raise ValueError("Erro ao recortar a placa da imagem")
    
    return imagem_placa, placa_bbox, carro_bbox, confianca_placa


def classificar_tipo_placa(imagem_placa, modelo_classificacao, device=None, imgsz=None):
    """
    Etapa 2: Classifica a placa como 'mercosul' ou 'antigo'
    
    Args:
        imagem_placa: Imagem cropada da placa (numpy array)
        modelo_classificacao: Modelo YOLO de classificação carregado
        device: Dispositivo opcional de inferência (ex.: 'cpu', '0')
        imgsz: Resolução de entrada opcional para classificação
        
    Returns:
        tuple: (tipo_placa, confianca_classificacao)
        tipo_placa será 'mercosul' ou 'antigo'
    """
    imgsz_validado = _validar_imgsz(imgsz, "imgsz")

    # Inferência do modelo de classificação
    kwargs_inferencia = {"verbose": False}
    if device is not None:
        kwargs_inferencia["device"] = device
    if imgsz_validado is not None:
        kwargs_inferencia["imgsz"] = imgsz_validado
    results = modelo_classificacao(imagem_placa, **kwargs_inferencia)
    
    # Obter classe prevista
    top1_idx = results[0].probs.top1
    tipo_placa = results[0].names[top1_idx]
    confianca = float(results[0].probs.top1conf)
    
    return tipo_placa, confianca


def detectar_e_ler_caracteres(imagem_placa, tipo_placa, modelo_piv, modelo_renavam, salvar_resultados=True, device=None, imgsz=None):
    """
    Etapa 3: Detecta caracteres, ordena e valida com regex
    
    Args:
        imagem_placa: Imagem cropada da placa (numpy array)
        tipo_placa: String 'mercosul' ou 'antigo'
        modelo_piv: Modelo YOLO para caracteres Mercosul (PIV)
        modelo_renavam: Modelo YOLO para caracteres Antigo (RENAVAM)
        device: Dispositivo opcional de inferência (ex.: 'cpu', '0')
        imgsz: Resolução de entrada opcional para o OCR
        
    Returns:
        tuple: (placa_final, valida, confianca_media_caracteres, placa_bruta)
    """
    imgsz_validado = _validar_imgsz(imgsz, "imgsz")

    # Selecionar modelo baseado no tipo de placa
    if str(tipo_placa).strip().lower() in {"antigo", "renavam"}:
        modelo_caracteres = modelo_renavam
        padrao_validacao = "antigo"
    else:  # mercosul
        modelo_caracteres = modelo_piv
        padrao_validacao = "mercosul"
    
    # Inferência do modelo de detecção de caracteres
    nome_saida_caracteres = f"predict_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    kwargs_ocr = {
        "verbose": False,
        "show_conf": True,
        "show_boxes": True,
        "show_labels": True,
        "save": salvar_resultados,
        # API unificada Ultralytics >= 8.4.225: nms=None usa ramo one2many + NMS externo (iou=0.25)
        "nms": None,
        "iou": 0.25,
        "save_txt": salvar_resultados,
        "project": "runs/detect/placa_caracteres",
        "name": nome_saida_caracteres,
        "exist_ok": False,
    }
    if device is not None:
        kwargs_ocr["device"] = device
    if imgsz_validado is not None:
        kwargs_ocr["imgsz"] = imgsz_validado
    results = modelo_caracteres(imagem_placa, **kwargs_ocr)
    
    # Ordenar caracteres diretamente pelas caixas sem serializar JSON no hot path
    placa_bruta = ordenar_caixas_ocr(results[0].boxes, results[0].names)
    
    # Validar e corrigir com regex
    placa_corrigida = corrigir_placa(placa_bruta, padrao=padrao_validacao)
    valida = isinstance(placa_corrigida, str)
    placa_final = placa_corrigida if valida else placa_bruta
    
    # Calcular confiança média dos caracteres
    if len(results[0].boxes) > 0:
        confiancias = [float(box.conf[0]) for box in results[0].boxes]
        confianca_media = sum(confiancias) / len(confiancias)
    else:
        confianca_media = 0.0
    
    if logging.getLogger().isEnabledFor(logging.DEBUG):
        logging.debug("Detecções OCR: %s", results[0].to_json())

    return placa_final, valida, confianca_media, placa_bruta


def processar_placa(imagem_path, 
                    # Caminhos padrão dos modelos YOLO26 (configuração M-N-M-M)
                    modelo_deteccao_path="Models/V26/V26Medium/detection.pt",
                    modelo_classificacao_path="Models/V26/V26Nano/classification.pt",
                    modelo_piv_path="Models/V26/V26Medium/mercosur.pt",
                    modelo_renavam_path="Models/V26/V26Medium/renavam.pt",
                    # Caminhos para os modelos Nano da YOLO26
                    #modelo_deteccao_path="Models/V26/V26Nano/Nano_Dataset_Matheus_Car_Plate.pt",
                    #modelo_classificacao_path="Models/V26/V26Nano/renavam_piv_classification.pt",
                    #modelo_piv_path="Models/V26/V26Nano/Nano_MERCOSUL-NEW.pt",
                    #modelo_renavam_path="Models/V26/V26Nano/Nano_Plate_Characters_RENAVAM.pt",
                    # Modelos V11 ExtraLarge
                    #modelo_deteccao_path="Models/V11ExtraLarge/plate_car_detection.pt",
                    #modelo_classificacao_path="Models/V11ExtraLarge/classify_mercosul_renavam.pt",
                    #modelo_piv_path="Models/V11ExtraLarge/mercosul_characters.pt",
                    #modelo_renavam_path="Models\V11ExtraLarge/renavam_characters.pt",
                    usar_classificacao_cor=False,
                    limiar_confianca_cor=0.85,
                    salvar_crop=False,
                    pasta_crops="crops_placas",
                    debug_preprocessamento=False,
                    pasta_debug="crops_debug",
                    usar_preprocessamento_classificador=True,
                    indice_saida=None,
                    salvar_resultados_yolo=True,
                    retornar_entradas_benchmark=False,
                    modo_embarcado=False,
                    formato_modelo=None,
                    device=None,
                    imgsz_deteccao=IMGSZ_PADRAO_DETECCAO,
                    imgsz_classificacao=IMGSZ_PADRAO_CLASSIFICACAO,
                    imgsz_ocr=IMGSZ_PADRAO_OCR):
    """
    Função principal do pipeline que orquestra todas as etapas
    
    Args:
        imagem_path: Caminho para a imagem a ser processada
        modelo_deteccao_path: Caminho para o modelo de detecção de placas
        modelo_classificacao_path: Caminho para o modelo de classificação
        modelo_piv_path: Caminho para o modelo de caracteres Mercosul
        modelo_renavam_path: Caminho para o modelo de caracteres Antigo
        usar_classificacao_cor: Se True, usa análise de histograma (faixa azul) em vez do modelo YOLO
            para classificar Mercosul vs Antigo. Mais rápido (~1ms vs ~20ms), sem GPU.
            Se a confiança da cor for insuficiente, faz fallback para o modelo YOLO.
        limiar_confianca_cor: Confiança mínima da classificação por cor para aceitar
            sem fallback para o modelo (padrão: 0.85). Só usado quando usar_classificacao_cor=True.
        salvar_crop: Se True, salva a imagem cropada da placa original
        pasta_crops: Pasta onde salvar as imagens cropadas originais
        debug_preprocessamento: Se True, salva imagens de debug (crop original e pré-processada)
            com overlay do tipo/metodo/confiança de classificação
        pasta_debug: Pasta onde salvar as imagens de debug
        usar_preprocessamento_classificador: Se False, o classificador Mercosul/Antigo recebe o crop
            ORIGINAL (sem correção de perspectiva / melhorias). O OCR continua usando a imagem pré-processada.
        indice_saida: Índice numérico usado para nomear a pasta de saída do YOLO
        modo_embarcado: Se True, força desativação de todo I/O em disco
            (`salvar_resultados_yolo=False`, `salvar_crop=False`, `debug_preprocessamento=False`).
        formato_modelo: Formato opcional para resolver a extensão/sufixo dos modelos
            ('.pt', '.onnx', '.engine', '_ncnn_model' ou 'pt', 'onnx', 'engine', 'ncnn').
        device: Dispositivo opcional de inferência repassado ao YOLO (ex.: 'cpu', '0').
        imgsz_deteccao: Resolução de entrada para a etapa de detecção (padrão: 640).
        imgsz_classificacao: Resolução de entrada para o classificador YOLO (padrão: 320).
        imgsz_ocr: Resolução de entrada para a etapa de OCR de caracteres (padrão: 640).
    Returns:
        dict: Dicionário com todas as informações da placa processada
    """
    imgsz_det_efetivo = (
        IMGSZ_PADRAO_DETECCAO
        if imgsz_deteccao is None
        else _validar_imgsz(imgsz_deteccao, "imgsz_deteccao")
    )
    imgsz_cls_efetivo = (
        IMGSZ_PADRAO_CLASSIFICACAO
        if imgsz_classificacao is None
        else _validar_imgsz(imgsz_classificacao, "imgsz_classificacao")
    )
    imgsz_ocr_efetivo = (
        IMGSZ_PADRAO_OCR
        if imgsz_ocr is None
        else _validar_imgsz(imgsz_ocr, "imgsz_ocr")
    )

    if modo_embarcado:
        salvar_crop = False
        debug_preprocessamento = False
        salvar_resultados_yolo = False

    if formato_modelo is not None:
        modelo_deteccao_path = resolver_caminho_modelo_formato(modelo_deteccao_path, formato_modelo)
        modelo_classificacao_path = resolver_caminho_modelo_formato(modelo_classificacao_path, formato_modelo)
        modelo_piv_path = resolver_caminho_modelo_formato(modelo_piv_path, formato_modelo)
        modelo_renavam_path = resolver_caminho_modelo_formato(modelo_renavam_path, formato_modelo)

    # Carregar imagem
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        raise ValueError(f"Erro ao carregar imagem: {imagem_path}")

    import os
    nome_original = os.path.splitext(os.path.basename(imagem_path))[0]
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    caminho_crop_original = None
    caminho_debug = None
    caminho_debug_crop = None
    
    # Carregar apenas o detector inicial (modelos de classificação/OCR são carregados sob demanda)
    modelo_deteccao = carregar_modelo_com_cache(modelo_deteccao_path, task='detect')

    # Modelo de classificação só é carregado se necessário
    modelo_classificacao = None
    if not usar_classificacao_cor:
        modelo_classificacao = carregar_modelo_com_cache(modelo_classificacao_path, task='classify')
    
    # Etapa 1: Detectar e validar placa
    kwargs_etapa1 = {
        "indice_saida": indice_saida,
        "salvar_resultados": salvar_resultados_yolo,
    }
    if device is not None:
        kwargs_etapa1["device"] = device
    if imgsz_det_efetivo != IMGSZ_PADRAO_DETECCAO:
        kwargs_etapa1["imgsz"] = imgsz_det_efetivo
    imagem_placa, placa_bbox, carro_bbox, conf_deteccao = detectar_e_validar_placa(
        imagem, modelo_deteccao, **kwargs_etapa1
    )
    
    # Salvar crop original (antes do pré-processamento) se solicitado
    if salvar_crop:
        os.makedirs(pasta_crops, exist_ok=True)
        nome_crop_original = f"{nome_original}_crop_original_{timestamp_str}.jpg"
        caminho_crop_original = os.path.join(pasta_crops, nome_crop_original)
        cv2.imwrite(caminho_crop_original, imagem_placa)
    
    # Etapa 1.5: Correção de perspectiva CONDICIONAL (só se necessário)
    imagem_placa_processada = corrigir_perspectiva_placa(
        imagem_placa, 
        aplicar_sempre=False,  #  Só aplica se placa estiver inclinada
        threshold_angulo=3.0,  # Ângulo mínimo de 3° para aplicar correção
        debug=False
    )
    
    # Etapa 1.6: Aplicar melhorias de qualidade CONDICIONAIS (só se necessário)
    imagem_placa_processada = aplicar_melhorias_condicionais(imagem_placa_processada, conf_deteccao)

    # Imagem que vai para o classificador (pode desligar pré-processamento só nessa etapa)
    imagem_para_classificar = imagem_placa_processada if usar_preprocessamento_classificador else imagem_placa
    
    # Etapa 2: Classificar tipo da placa
    metodo_classificacao = "modelo"
    tipo_placa_cor = None
    conf_cor = None
    pct_azul = None
    tipo_placa_modelo = None
    conf_modelo = None
    
    if usar_classificacao_cor:
        # Classificação por análise de cor (histograma HSV)
        tipo_placa_cor, conf_cor, pct_azul = classificar_placa_por_cor(imagem_para_classificar)
        
        if conf_cor >= limiar_confianca_cor:
            # Confiança suficiente → usar classificação por cor
            tipo_placa = tipo_placa_cor
            conf_classificacao = conf_cor
            metodo_classificacao = "cor"
            logging.info(
                f"Classificação por COR: {tipo_placa} "
                f"(conf={conf_cor:.2f}, azul={pct_azul:.1f}%)"
            )
        else:
            # Confiança insuficiente → fallback para modelo YOLO
            logging.info(
                f"Classificação por cor incerta (conf={conf_cor:.2f}, azul={pct_azul:.1f}%) "
                f"→ Fallback para modelo YOLO"
            )
            if modelo_classificacao is None:
                modelo_classificacao = carregar_modelo_com_cache(modelo_classificacao_path, task='classify')
            kwargs_etapa2 = {}
            if device is not None:
                kwargs_etapa2["device"] = device
            if imgsz_cls_efetivo != IMGSZ_PADRAO_CLASSIFICACAO:
                kwargs_etapa2["imgsz"] = imgsz_cls_efetivo
            tipo_placa_modelo, conf_modelo = classificar_tipo_placa(
                imagem_para_classificar, modelo_classificacao, **kwargs_etapa2
            )
            tipo_placa = tipo_placa_modelo
            conf_classificacao = conf_modelo
            metodo_classificacao = "modelo (fallback)"
    else:
        # Classificação pelo modelo YOLO (comportamento original)
        kwargs_etapa2 = {}
        if device is not None:
            kwargs_etapa2["device"] = device
        if imgsz_cls_efetivo != IMGSZ_PADRAO_CLASSIFICACAO:
            kwargs_etapa2["imgsz"] = imgsz_cls_efetivo
        tipo_placa_modelo, conf_modelo = classificar_tipo_placa(
            imagem_para_classificar, modelo_classificacao, **kwargs_etapa2
        )
        tipo_placa = tipo_placa_modelo
        conf_classificacao = conf_modelo

    if debug_preprocessamento:
        os.makedirs(pasta_debug, exist_ok=True)

        origem_img_classif = "preprocessado" if usar_preprocessamento_classificador else "crop"

        linhas_debug = [
            f"Final: {str(tipo_placa).lower()} | metodo: {metodo_classificacao} | conf: {conf_classificacao:.2f}",
            f"Deteccao: {conf_deteccao:.2f}",
            f"ImgClassif: {origem_img_classif}",
        ]
        if tipo_placa_modelo is not None and conf_modelo is not None:
            linhas_debug.append(f"Modelo: {str(tipo_placa_modelo).lower()} | conf: {conf_modelo:.2f}")
        if tipo_placa_cor is not None and conf_cor is not None and pct_azul is not None:
            linhas_debug.append(
                f"Cor: {str(tipo_placa_cor).lower()} | conf: {conf_cor:.2f} | azul: {pct_azul:.1f}%"
            )

        nome_debug = f"{nome_original}_preprocessed_{timestamp_str}.jpg"
        caminho_debug = os.path.join(pasta_debug, nome_debug)
        img_debug = _anotar_imagem_com_texto(imagem_placa_processada, linhas_debug)
        cv2.imwrite(caminho_debug, img_debug)

        nome_debug_crop = f"{nome_original}_crop_{timestamp_str}.jpg"
        caminho_debug_crop = os.path.join(pasta_debug, nome_debug_crop)
        img_debug_crop = _anotar_imagem_com_texto(imagem_placa, linhas_debug)
        cv2.imwrite(caminho_debug_crop, img_debug_crop)

        logging.info(f"Debug pré-processado salvo: {caminho_debug}")
    
    # Etapa 3: Carregar sob demanda apenas o modelo de OCR correspondente ao tipo classificado
    modelo_piv = None
    modelo_renavam = None
    if str(tipo_placa).strip().lower() in {"antigo", "renavam"}:
        modelo_renavam = carregar_modelo_com_cache(modelo_renavam_path, task='detect')
    else:
        modelo_piv = carregar_modelo_com_cache(modelo_piv_path, task='detect')

    # Detectar e ler caracteres (usando imagem pré-processada)
    kwargs_etapa3 = {"salvar_resultados": salvar_resultados_yolo}
    if device is not None:
        kwargs_etapa3["device"] = device
    if imgsz_ocr_efetivo != IMGSZ_PADRAO_OCR:
        kwargs_etapa3["imgsz"] = imgsz_ocr_efetivo
    placa_final, valida, conf_caracteres, placa_bruta = detectar_e_ler_caracteres(
        imagem_placa_processada, tipo_placa, modelo_piv, modelo_renavam, **kwargs_etapa3
    )
    
    # Etapa 3.5: Validar com tolerância (APENAS para métricas, não altera resultado)
    placa_original, foi_corrigida, placa_sugerida = validar_com_tolerancia(
        placa_bruta, padrao=tipo_placa
    )
    # Nota: Mesmo se foi_corrigida=True, NÃO aceitamos a placa_sugerida em produção!
    # Isso é apenas para logging e análise de erros do modelo
    
    # Logging de confusões detectadas para análise
    if foi_corrigida:
        logging.warning(
            f"[ANÁLISE OCR] Possível confusão detectada:\n"
            f"  Placa lida: {placa_original}\n"
            f"  Sugestão:   {placa_sugerida}\n"
            f"  Imagem: {imagem_path}"
        )
    
    # Montar resultado completo
    resultado = {
        "placa": placa_final,
        "placa_bruta": placa_bruta,
        "tipo": tipo_placa,
        "valida": valida,
        "confianca": {
            "deteccao_placa": round(conf_deteccao, 3),
            "classificacao": round(conf_classificacao, 3),
            "caracteres_media": round(conf_caracteres, 3)
        },
        "metodo_classificacao": metodo_classificacao,
        "coordenadas": {
            "placa_bbox": placa_bbox.tolist(),
            "carro_bbox": carro_bbox.tolist()
        },
        "caracteres_detectados": len(placa_bruta),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "crop_salvo": caminho_crop_original if salvar_crop else None,
        "debug_preprocessado": caminho_debug if debug_preprocessamento else None,
        "debug_crop": caminho_debug_crop if debug_preprocessamento else None,
        "analise_ocr": {
            "foi_corrigida": foi_corrigida,
            "placa_sugerida": placa_sugerida if foi_corrigida else None
        },
        "runtime": {
            "formato_modelo": (
                normalizar_formato_modelo(formato_modelo)
                or (
                    "_ncnn_model"
                    if str(modelo_deteccao_path).lower().endswith("_ncnn_model")
                    else Path(str(modelo_deteccao_path)).suffix
                )
                or "custom"
            ),
            "device": device,
        },
        "resolucoes": {
            "deteccao": imgsz_det_efetivo,
            "classificacao": imgsz_cls_efetivo,
            "ocr": imgsz_ocr_efetivo,
        },
    }

    if retornar_entradas_benchmark:
        resultado["_benchmark_imagem_original"] = imagem
        resultado["_benchmark_crop_processado"] = imagem_placa_processada
        resultado["_benchmark_tipo"] = tipo_placa
    
    return resultado
