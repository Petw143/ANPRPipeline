import cv2
import numpy as np


def precisa_correcao_perspectiva(imagem_crop, threshold_angulo=3.0, debug=False):
    """
    Detecta rapidamente se a placa precisa de correção de perspectiva SEM aplicar o warp.
    Muito mais rápido (~2ms) que corrigir_perspectiva_placa completa (~20ms).
    
    Args:
        imagem_crop: Imagem cropada da placa
        threshold_angulo: Ângulo mínimo (graus) para considerar necessário corrigir
        debug: Se True, exibe informações de debug
        
    Returns:
        tuple: (precisa_corrigir: bool, angulo: float)
    """
    if imagem_crop is None or imagem_crop.size == 0:
        return False, 0.0
    
    # Conversão rápida para gray
    if len(imagem_crop.shape) == 3:
        gray = cv2.cvtColor(imagem_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = imagem_crop.copy()
    
    # Detecção rápida de bordas
    edges = cv2.Canny(gray, 50, 150)
    
    # Hough Lines para detectar ângulo dominante
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
    
    if lines is None or len(lines) == 0:
        # Sem linhas detectadas, assumir que está reta
        if debug:
            print("Nenhuma linha detectada. Assumindo placa reta.")
        return False, 0.0
    
    # Calcular ângulo médio das linhas horizontais (placas geralmente têm linhas horizontais fortes)
    angulos = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angulo = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Normalizar para 0-90
        angulo = abs(angulo) if abs(angulo) <= 45 else 90 - abs(angulo)
        angulos.append(angulo)
    
    if not angulos:
        return False, 0.0
    
    angulo_medio = np.median(angulos)
    precisa = angulo_medio > threshold_angulo
    
    if debug:
        print(f"Ângulo médio detectado: {angulo_medio:.1f}°")
        print(f"Precisa correção: {'SIM' if precisa else 'NÃO'}")
    
    return precisa, angulo_medio


def corrigir_perspectiva_placa(
    imagem_crop,
    aplicar_sempre=False,
    threshold_angulo=3.0,
    area_minima_percentual=5.0,
    debug=False,
):
    """
    Corrige a perspectiva de uma placa já cropada, transformando-a em uma visão frontal retangular.
    
    Esta função tenta detectar o contorno da placa e aplicar uma transformação de perspectiva
    para "desentortar" a imagem. Se não conseguir detectar um contorno válido, retorna a imagem original.
    
    Args:
        imagem_crop (np.array): Imagem já cropada da placa (resultado da função crop_placa)
        aplicar_sempre (bool): Se False, verifica se precisa corrigir antes de processar (economiza ~15ms)
        threshold_angulo (float): Ângulo mínimo (graus) para aplicar correção quando aplicar_sempre=False
        area_minima_percentual (float): Área mínima do maior contorno em relação ao crop para aceitar o warp
        debug (bool): Se True, exibe informações de debug e retorna imagens intermediárias
        
    Returns:
        np.array: Imagem da placa com perspectiva corrigida
        ou a imagem original se a correção falhar ou não for necessária
    """
    
    if imagem_crop is None or imagem_crop.size == 0:
        print("Erro: Imagem vazia fornecida para correção de perspectiva")
        return imagem_crop
    
    # NOVO: Verificar se precisa corrigir ANTES de processar (economia de ~15ms por placa)
    if not aplicar_sempre:
        precisa, angulo = precisa_correcao_perspectiva(imagem_crop, threshold_angulo, debug)
        if not precisa:
            if debug:
                print(f"✓ Placa já está reta (ângulo: {angulo:.1f}°). Pulando correção de perspectiva.")
            return imagem_crop
        else:
            if debug:
                print(f"⚠ Placa inclinada ({angulo:.1f}°). Aplicando correção de perspectiva...")
    
    # Salvar dimensões originais
    altura_original, largura_original = imagem_crop.shape[:2]
    
    # Converter para escala de cinza
    if len(imagem_crop.shape) == 3:
        gray = cv2.cvtColor(imagem_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = imagem_crop.copy()

    # Bloqueia imagens com pouca estrutura de bordas, onde a binarização costuma
    # gerar contornos falsos que atrapalham mais do que ajudam.
    edges = cv2.Canny(gray, 50, 150)
    densidade_bordas = np.count_nonzero(edges) / edges.size
    if densidade_bordas < 0.005:
        if debug:
            print(
                f"Pouca estrutura de bordas ({densidade_bordas:.4f}). "
                "Retornando imagem original."
            )
        return imagem_crop
    
    # Aplicar blur para reduzir ruído
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Binarização adaptativa (melhor que threshold simples para iluminação variada)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Aplicar operações morfológicas para limpar a imagem
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
    
    # Encontrar contornos
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        if debug:
            print("Nenhum contorno encontrado. Retornando imagem original.")
        return imagem_crop
    
    # Encontrar o maior contorno (assumindo que é a placa)
    maior_contorno = max(contours, key=cv2.contourArea)
    
    # Calcular área do contorno vs área da imagem
    area_contorno = cv2.contourArea(maior_contorno)
    area_imagem = altura_original * largura_original
    percentual_area = (area_contorno / area_imagem) * 100
    
    if debug:
        print(f"Área do contorno: {percentual_area:.1f}% da imagem")
        print(f"Total de contornos encontrados: {len(contours)}")

    # Evita warpar ruído pequeno demais, que costuma piorar placas inclinadas
    # quando o algoritmo pega texto interno, bordas parciais ou contornos espúrios.
    # Também evita o caso em que a binarização faz o contorno crescer demais
    # e ocupar praticamente todo o crop, o que costuma indicar falso contorno.
    if percentual_area < area_minima_percentual or percentual_area > 99.7:
        if debug:
            print(
                f"Contorno fora da faixa aceitável ({percentual_area:.1f}%). "
                "Retornando imagem original."
            )
        return imagem_crop
        
    if debug:
        # Salvar imagens intermediárias
        cv2.imwrite("debug_1_gray.jpg", gray)
        cv2.imwrite("debug_2_thresh.jpg", thresh)
        cv2.imwrite("debug_3_morph.jpg", morph)

        # Desenhar contornos na imagem original
        img_contornos = imagem_crop.copy()
        cv2.drawContours(img_contornos, [maior_contorno], -1, (0, 255, 0), 2)
        cv2.imwrite("debug_4_contorno.jpg", img_contornos)
        print("Imagens de debug salvas: debug_1_gray.jpg, debug_2_thresh.jpg, debug_3_morph.jpg, debug_4_contorno.jpg")
    
    # Aproximar o contorno para um polígono
    perimetro = cv2.arcLength(maior_contorno, True)
    aproximacao = cv2.approxPolyDP(maior_contorno, 0.02 * perimetro, True)
    
    if debug:
        print(f"Polígono aproximado tem {len(aproximacao)} pontos")
    
    # Verificar se conseguimos um quadrilátero (4 pontos)
    if len(aproximacao) == 4:
        # Temos um quadrilátero! Vamos fazer o warping
        pontos = aproximacao.reshape(4, 2).astype(np.float32)
        
        # Ordenar os pontos: [top-left, top-right, bottom-right, bottom-left]
        pontos_ordenados = ordenar_pontos(pontos)
        
        # Calcular dimensões da nova imagem baseado nas distâncias
        largura_nova, altura_nova = calcular_dimensoes_warp(pontos_ordenados)
        
        # Definir pontos de destino (retângulo perfeito)
        pontos_destino = np.array([
            [0, 0],
            [largura_nova - 1, 0],
            [largura_nova - 1, altura_nova - 1],
            [0, altura_nova - 1]
        ], dtype=np.float32)
        
        # Calcular matriz de transformação de perspectiva
        matriz = cv2.getPerspectiveTransform(pontos_ordenados, pontos_destino)
        
        # Aplicar transformação
        imagem_warped = cv2.warpPerspective(
            imagem_crop, matriz, (int(largura_nova), int(altura_nova))
        )
        
        if debug:
            print(f"Perspectiva corrigida com sucesso. Dimensões: {int(largura_nova)}x{int(altura_nova)}")
            print(f"Pontos originais:\n{pontos_ordenados}")
        
        return imagem_warped
    
    else:
        # Não conseguimos um quadrilátero perfeito
        # Vamos tentar usar o retângulo mínimo rotacionado
        rect = cv2.minAreaRect(maior_contorno)
        box = cv2.boxPoints(rect)
        box = box.astype(np.int32)
        
        angulo = rect[2]
        if debug:
            print(f"Usando retângulo rotacionado. Ângulo: {angulo:.1f}°")
        
        pontos = box.astype(np.float32)
        pontos_ordenados = ordenar_pontos(pontos)
        
        largura_nova, altura_nova = calcular_dimensoes_warp(pontos_ordenados)
        
        pontos_destino = np.array([
            [0, 0],
            [largura_nova - 1, 0],
            [largura_nova - 1, altura_nova - 1],
            [0, altura_nova - 1]
        ], dtype=np.float32)
        
        matriz = cv2.getPerspectiveTransform(pontos_ordenados, pontos_destino)
        imagem_warped = cv2.warpPerspective(
            imagem_crop, matriz, (int(largura_nova), int(altura_nova))
        )
        
        return imagem_warped


def ordenar_pontos(pontos):
    """
    Ordena 4 pontos na ordem: top-left, top-right, bottom-right, bottom-left.
    Usa particionamento esquerda/direita por X e ordenação vertical por Y,
    evitando colisão de vértices em polígonos rotacionados próximos de 45°.

    Args:
        pontos: Array numpy com 4 pontos (x, y)

    Returns:
        Array numpy com pontos ordenados
    """
    pts = np.asarray(pontos, dtype=np.float32).reshape(4, 2)

    indices_x = sorted(range(4), key=lambda i: (float(pts[i, 0]), float(pts[i, 1])))
    esquerda = [pts[i] for i in indices_x[:2]]
    direita = [pts[i] for i in indices_x[2:]]

    esquerda.sort(key=lambda p: (float(p[1]), float(p[0])))
    direita.sort(key=lambda p: (float(p[1]), float(p[0])))

    tl, bl = esquerda[0], esquerda[1]
    tr, br = direita[0], direita[1]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def calcular_dimensoes_warp(pontos):
    """
    Calcula as dimensões ideais para a imagem warped baseado nas distâncias entre pontos
    
    Args:
        pontos: Array numpy com 4 pontos ordenados [tl, tr, br, bl]
        
    Returns:
        tuple: (largura, altura) para a nova imagem
    """
    (tl, tr, br, bl) = pontos
    
    # Calcular larguras (topo e base)
    largura_superior = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    largura_inferior = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    largura_maxima = max(int(largura_superior), int(largura_inferior))
    
    # Calcular alturas (esquerda e direita)
    altura_esquerda = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    altura_direita = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    altura_maxima = max(int(altura_esquerda), int(altura_direita))
    
    # Garantir dimensões mínimas
    largura_maxima = max(largura_maxima, 100)
    altura_maxima = max(altura_maxima, 30)
    
    return (largura_maxima, altura_maxima)


# --- Exemplo de Uso ---
if __name__ == "__main__":
    # Teste com uma imagem de exemplo
    # Criar imagem simulada de placa com perspectiva
    largura, altura = 400, 200
    img_teste = np.ones((altura, largura, 3), dtype=np.uint8) * 255
    
    # Simular placa inclinada
    pontos_origem = np.array([[50, 50], [350, 30], [380, 150], [20, 170]], dtype=np.float32)
    pontos_destino = np.array([[0, 0], [400, 0], [400, 200], [0, 200]], dtype=np.float32)
    
    matriz = cv2.getPerspectiveTransform(pontos_destino, pontos_origem)
    img_inclinada = cv2.warpPerspective(img_teste, matriz, (largura, altura))
    
    # Desenhar texto na imagem
    cv2.putText(img_inclinada, "ABC1D23", (80, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    
    print("Testando correção de perspectiva...")
    img_corrigida = corrigir_perspectiva_placa(img_inclinada, debug=True)
    
    print(f"\nImagem original: {img_inclinada.shape}")
    print(f"Imagem corrigida: {img_corrigida.shape}")
