import cv2
import numpy as np
import logging


def aplicar_melhorias_condicionais(imagem_placa, confianca_deteccao):
    """
    Aplica melhorias de qualidade de forma CONDICIONAL baseado em heurísticas.
    Isso evita processamento desnecessário quando a placa já está boa.
    
    Args:
        imagem_placa (np.array): Imagem cropada da placa
        confianca_deteccao (float): Confiança da detecção inicial (0-1)
        
    Returns:
        np.array: Imagem melhorada (ou original se não precisar)
    
    Condições para aplicar melhorias:
        1. Placa muito pequena (< 200x60 pixels) → SEMPRE melhora
        2. Confiança baixa (< 0.75) → Pode indicar placa torta ou mal iluminada
    
    Example:
        >>> crop = cv2.imread("placa.jpg")
        >>> melhorada = aplicar_melhorias_condicionais(crop, confianca=0.95)
        >>> # Se placa grande e boa confiança: retorna original (sem processamento)
    """
    altura, largura = imagem_placa.shape[:2]
    
    aplicou_melhoria = False
    
    # CONDIÇÃO 1: Placa muito pequena (sempre melhorar)
    if largura < 200 or altura < 60:
        logging.info(f"Placa pequena detectada ({largura}x{altura}px) - Aplicando upscale")
        imagem_placa = upscale_e_melhorar_contraste(imagem_placa, tamanho_minimo=(320, 100))
        aplicou_melhoria = True
    
    # CONDIÇÃO 2: Confiança baixa na detecção (pode estar torta/mal iluminada)
    elif confianca_deteccao < 0.75:
        logging.info(f"Baixa confiança na detecção ({confianca_deteccao:.2f}) - Melhorando qualidade")
        imagem_placa = upscale_e_melhorar_contraste(imagem_placa, tamanho_minimo=(320, 100))
        aplicou_melhoria = True
    
    if not aplicou_melhoria:
        logging.info(f"Placa com boa qualidade ({largura}x{altura}px, conf: {confianca_deteccao:.2f}) - Sem melhorias necessárias")
    
    return imagem_placa


def upscale_e_melhorar_contraste(imagem_placa, 
                                  tamanho_minimo=(320, 100), 
                                  largura_maxima=640,
                                  aplicar_grayscale=False,
                                  aplicar_binarizacao=False,
                                  debug=False):
    """
    Aumenta tamanho e melhora qualidade de placas pequenas para OCR:
    - Faz upscaling se a imagem for muito pequena (mín: 320x100, respeitando largura_maxima)
    - Aplica sharpening para realçar bordas
    - Melhora contraste
    - OPCIONAL: Escala de cinza e binarização (use com cautela!)
    
    Args:
        imagem_placa (np.array): Imagem cropada da placa
        tamanho_minimo (tuple): (largura_min, altura_min) em pixels (padrão: 320x100)
        largura_maxima (int | None): Teto de largura após upscale para evitar crops excessivos
            (padrão: 640, mantendo filtro bilateral ativo < 800 px)
        aplicar_grayscale (bool): Converte para escala de cinza (⚠️ só use se modelo foi treinado assim)
        aplicar_binarizacao (bool): Aplica threshold binário (⚠️ pode perder informação)
        debug (bool): Se True, mostra informações de debug
        
    Returns:
        np.array: Imagem com tamanho e qualidade otimizados
        
    Nota:
        - Proporção 320x100 com teto largura_maxima=640 evita superdimensionamento
          (ex.: 1920x640), reduzindo custo de CPU e preservando o filtro bilateral.
        - Grayscale/Binarização: Use APENAS se o modelo foi treinado com essas transformações!
    """
    
    if imagem_placa is None or imagem_placa.size == 0:
        return imagem_placa
    
    altura, largura = imagem_placa.shape[:2]
    largura_min, altura_min = tamanho_minimo
    
    if debug:
        print(f"Dimensões originais: {largura}x{altura}")
    
    # 1. UPSCALING SE NECESSÁRIO
    if largura < largura_min or altura < altura_min:
        # Calcular fator de escala para atingir tamanho mínimo
        escala_largura = largura_min / largura if largura < largura_min else 1.0
        escala_altura = altura_min / altura if altura < altura_min else 1.0
        escala = max(escala_largura, escala_altura)

        if largura_maxima and (largura * escala) > largura_maxima:
            escala = min(escala, largura_maxima / largura)

        # Calcular novas dimensões mantendo proporção
        nova_largura = max(1, int(round(largura * escala)))
        nova_altura = max(1, int(round(altura * escala)))
        
        # INTER_CUBIC: Bom balanço entre qualidade e velocidade
        # INTER_LANCZOS4: Melhor qualidade, um pouco mais lento (ainda ok para embarcado)
        imagem_placa = cv2.resize(
            imagem_placa, 
            (nova_largura, nova_altura), 
            interpolation=cv2.INTER_CUBIC
        )
        
        if debug:
            print(f"Upscaling aplicado: {largura}x{altura} -> {nova_largura}x{nova_altura} (escala: {escala:.2f}x)")
    
    # 2. SHARPENING (Realça bordas dos caracteres)
    # Usa unsharp masking - técnica leve e eficaz
    gaussian = cv2.GaussianBlur(imagem_placa, (0, 0), 2.0)
    imagem_placa = cv2.addWeighted(imagem_placa, 1.5, gaussian, -0.5, 0)
    
    if debug:
        print("Sharpening aplicado")
    
    # 3. MELHORIA DE CONTRASTE (CLAHE - Adaptive Histogram Equalization)
    # Aplica em cada canal de cor separadamente
    if len(imagem_placa.shape) == 3:
        # Converter para LAB (melhor para ajustar luminosidade)
        lab = cv2.cvtColor(imagem_placa, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Aplicar CLAHE apenas no canal L (luminosidade)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Recombinar e converter de volta para BGR
        lab = cv2.merge([l, a, b])
        imagem_placa = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        if debug:
            print("CLAHE aplicado (melhoria de contraste)")
    else:
        # Se já estiver em escala de cinza
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        imagem_placa = clahe.apply(imagem_placa)
    
    # 4. REDUÇÃO DE RUÍDO (Bilateral Filter - preserva bordas)
    # Apenas se a imagem não for muito grande (para não travar embarcado)
    altura_final, largura_final = imagem_placa.shape[:2]
    if largura_final < 800:  # Não aplicar em imagens muito grandes
        imagem_placa = cv2.bilateralFilter(imagem_placa, 5, 50, 50)
        if debug:
            print("Filtro bilateral aplicado (redução de ruído)")
    
    # 5. ESCALA DE CINZA (OPCIONAL - use com cautela!)
    if aplicar_grayscale:
        if len(imagem_placa.shape) == 3:
            imagem_placa = cv2.cvtColor(imagem_placa, cv2.COLOR_BGR2GRAY)
            if debug:
                print("Convertido para escala de cinza (certifique-se que o modelo aceita!)")
        else:
            if debug:
                print("Imagem já está em escala de cinza")
    
    # 6. BINARIZAÇÃO (OPCIONAL - use com cautela!)
    if aplicar_binarizacao:
        # Se ainda está colorida, converter para cinza primeiro
        if len(imagem_placa.shape) == 3:
            gray = cv2.cvtColor(imagem_placa, cv2.COLOR_BGR2GRAY)
        else:
            gray = imagem_placa
        
        # Aplicar threshold adaptativo (melhor que simples)
        imagem_placa = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        if debug:
            print("Binarização aplicada (pode perder informação de gradiente!)")
    
    if debug:
        print(f"Dimensões finais: {largura_final}x{altura_final}")
        if len(imagem_placa.shape) == 3:
            print(f"Canais: {imagem_placa.shape[2]} (RGB)")
        else:
            print("Canais: 1 (Grayscale)")
    
    return imagem_placa


def redimensionar_para_tamanho_fixo(imagem_placa, tamanho_alvo=(640, 640)):
    """
    Redimensiona para tamanho fixo mantendo proporção (versão leve para embarcados)
    
    Args:
        imagem_placa (np.array): Imagem cropada da placa
        tamanho_alvo (tuple): (largura, altura) alvo
        
    Returns:
        np.array: Imagem redimensionada com padding
    """
    
    if imagem_placa is None or imagem_placa.size == 0:
        return imagem_placa
    
    altura, largura = imagem_placa.shape[:2]
    largura_alvo, altura_alvo = tamanho_alvo
    
    # Calcular proporção
    proporcao_original = largura / altura
    proporcao_alvo = largura_alvo / altura_alvo
    
    # Ajustar para manter proporção
    if proporcao_original > proporcao_alvo:
        # Imagem mais larga - ajustar pela largura
        nova_largura = largura_alvo
        nova_altura = int(largura_alvo / proporcao_original)
    else:
        # Imagem mais alta - ajustar pela altura
        nova_altura = altura_alvo
        nova_largura = int(altura_alvo * proporcao_original)
    
    # Resize com interpolação de qualidade
    imagem_redimensionada = cv2.resize(
        imagem_placa, 
        (nova_largura, nova_altura), 
        interpolation=cv2.INTER_CUBIC
    )
    
    # Adicionar padding se necessário para atingir tamanho exato
    if nova_largura < largura_alvo or nova_altura < altura_alvo:
        # Criar imagem com padding preto
        imagem_final = np.zeros((altura_alvo, largura_alvo, 3), dtype=np.uint8)
        
        # Calcular posição para centralizar
        y_offset = (altura_alvo - nova_altura) // 2
        x_offset = (largura_alvo - nova_largura) // 2
        
        # Colocar imagem redimensionada no centro
        imagem_final[y_offset:y_offset+nova_altura, x_offset:x_offset+nova_largura] = imagem_redimensionada
        
        return imagem_final
    
    return imagem_redimensionada


# --- Exemplo de Uso ---
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        caminho = sys.argv[1]
        img = cv2.imread(caminho)
        
        if img is None:
            print(f"Erro ao carregar: {caminho}")
            sys.exit(1)
        
        print("=== TESTE DE PRÉ-PROCESSAMENTO ===\n")
        
        # Testar versão completa
        print("1. Upscale e Melhoria de Contraste:")
        img_processada = upscale_e_melhorar_contraste(img, debug=True)
        cv2.imwrite("placa_melhorada_completa.jpg", img_processada)
        print("Salvo em: placa_melhorada_completa.jpg\n")
        
        # Testar versão simples
        print("2. Redimensionamento para Tamanho Fixo:")
        img_simples = redimensionar_para_tamanho_fixo(img)
        cv2.imwrite("placa_redimensionada.jpg", img_simples)
        print(f"Salvo em: placa_redimensionada.jpg (tamanho: {img_simples.shape[1]}x{img_simples.shape[0]})")
    else:
        print("Uso: python melhorar_qualidade_placa.py <caminho_da_imagem>")
