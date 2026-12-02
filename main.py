"""
Script principal para testar o pipeline de detecção e leitura de placas
Processa imagens do diretório Dataset/Test e compara os resultados com dataset_rotulos.json
"""

import argparse
import os
import json
import sys
import time
from pathlib import Path
from pipeline import processar_placa, PlacaForaDoCarroException
from Functions.validar_placa_mercosul import validar_placa, corrigir_placa


def carregar_rotulos(caminho_rotulos="Dataset/dataset_rotulos.json"):
    """Carrega o arquivo JSON de rótulos/ground-truth"""
    if not os.path.exists(caminho_rotulos):
        print(f"⚠️  Aviso: Arquivo de rótulos '{caminho_rotulos}' não encontrado.")
        return {}
    
    try:
        with open(caminho_rotulos, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  Erro ao carregar rótulos: {e}")
        return {}


def _extrair_placa_do_rotulo(rotulo_esperado):
    if isinstance(rotulo_esperado, dict):
        return rotulo_esperado.get("placa", rotulo_esperado.get("string", None))
    return rotulo_esperado


def _extrair_modelo_do_rotulo(rotulo_esperado):
    if isinstance(rotulo_esperado, dict):
        modelo = rotulo_esperado.get("modelo")
        if isinstance(modelo, list):
            modelos_limpos = [
                str(m).strip().lower()
                for m in modelo
                if m is not None and str(m).strip()
            ]
            return modelos_limpos or None
        if modelo is not None:
            modelo_limpo = str(modelo).strip().lower()
            return modelo_limpo or None
    return None


def _formatar_modelo(modelo):
    if modelo is None:
        return "não informado"
    if isinstance(modelo, list):
        unicos = list(
            dict.fromkeys(
                str(m).strip().lower()
                for m in modelo
                if m is not None and str(m).strip()
            )
        )
        return ", ".join(unicos) if unicos else "não informado"
    return str(modelo).strip().lower()


def comparar_modelo_com_rotulo(modelo_detectado, rotulo_esperado):
    """
    Compara o modelo de placa detectado com o modelo esperado do rótulo.
    Suporta string única e lista de strings (ex.: imagem com múltiplas placas).
    """
    modelo_esperado = _extrair_modelo_do_rotulo(rotulo_esperado)
    if modelo_esperado is None or not modelo_detectado:
        return None

    detectado_limpo = str(modelo_detectado).strip().lower()
    if isinstance(modelo_esperado, list):
        return detectado_limpo in modelo_esperado
    return detectado_limpo == modelo_esperado


def comparar_placa_com_rotulo(placa_obtida, rotulo_esperado):
    """
    Compara a placa obtida no pipeline com o rótulo esperado do dataset.
    Suporta strings únicas, listas de strings, dicionários com 'placa' e
    valores nulos/false.
    """
    rotulo = _extrair_placa_do_rotulo(rotulo_esperado)
    if not rotulo:
        return False

    placa_limpa = str(placa_obtida).upper().strip()

    # Caso 1: Rótulo é uma lista de strings
    if isinstance(rotulo, list):
        rotulos_limpos = [str(r).upper().strip() for r in rotulo if isinstance(r, (str, int, float))]
        return placa_limpa in rotulos_limpos

    # Caso 2: Rótulo é uma string única
    if isinstance(rotulo, str):
        return placa_limpa == rotulo.upper().strip()

    return False


def processar_diretorio_teste(
    diretorio_test="Dataset/Test",
    caminho_rotulos="./Dataset/dataset_rotulos.json",
    limite=None,
    debug_preprocessamento=False,
    usar_classificacao_cor=False,
    gerar_arquivo_resultados=False,
    formato_modelo=None,
    device=None,
    modo_embarcado=False,
    imgsz_deteccao=640,
    imgsz_classificacao=320,
    imgsz_ocr=640,
):
    """
    Processa todas as imagens do diretório de teste e compara com os rótulos.

    O arquivo JSON não é gerado por padrão. Passe
    ``gerar_arquivo_resultados=True`` apenas quando houver necessidade explícita
    de exportar os resultados para depuração ou análise externa.
    """
    if not os.path.exists(diretorio_test):
        print(f"Erro: Diretório '{diretorio_test}' não encontrado!")
        return

    # Carregar rótulos do JSON
    rotulos = carregar_rotulos(caminho_rotulos)

    extensoes_validas = ('.jpg', '.jpeg', '.png')
    imagens = sorted(
        [
            f for f in os.listdir(diretorio_test)
            if f.lower().endswith(extensoes_validas)
        ],
        key=lambda nome: int(Path(nome).stem) if Path(nome).stem.isdigit() else nome,
    )

    if not imagens:
        print(f"Nenhuma imagem encontrada em '{diretorio_test}'")
        return

    if limite:
        imagens = imagens[:limite]

    print(f"Encontradas {len(imagens)} imagens para processar")
    if (
        formato_modelo is not None
        or device is not None
        or (imgsz_deteccao, imgsz_classificacao, imgsz_ocr) != (640, 320, 640)
    ):
        print(
            f"Formato de modelos: {formato_modelo or 'padrão (.pt)'} | "
            f"Device: {device or 'auto'} | "
            f"Resoluções (det/cls/ocr): {imgsz_deteccao}/{imgsz_classificacao}/{imgsz_ocr} | "
            f"Modo embarcado: {'Sim' if modo_embarcado else 'Não'}"
        )
    print()
    print("=" * 80)

    # Contadores
    total = len(imagens)
    sucessos = 0
    falhas = 0
    placas_validas = 0
    placas_invalidas = 0
    erros_deteccao = 0
    placas_fora_carro = 0

    # Métricas de acerto (Comparação com Ground Truth)
    acertos_ocr = 0
    erros_ocr = 0
    classificacoes_modelo_corretas = 0
    classificacoes_modelo_erradas = 0
    placas_so_apos_regex = 0
    placas_nao_passariam_mesmo_com_regex = 0

    resultados = []
    inicio_lote = time.perf_counter()

    for idx, imagem_nome in enumerate(imagens, 1):
        caminho_completo = os.path.join(diretorio_test, imagem_nome)
        rotulo_esperado = rotulos.get(imagem_nome, None)

        print(f"\n[{idx}/{total}] Processando: {imagem_nome}")
        print("-" * 80)

        try:
            resultado = processar_placa(
                caminho_completo,
                salvar_crop=not modo_embarcado,
                debug_preprocessamento=debug_preprocessamento,
                usar_classificacao_cor=usar_classificacao_cor,
                indice_saida=idx,
                modo_embarcado=modo_embarcado,
                formato_modelo=formato_modelo,
                device=device,
                imgsz_deteccao=imgsz_deteccao,
                imgsz_classificacao=imgsz_classificacao,
                imgsz_ocr=imgsz_ocr,
            )

            placa_predita = resultado['placa']
            placa_bruta = resultado.get('placa_bruta', placa_predita)
            correto = comparar_placa_com_rotulo(placa_predita, rotulo_esperado)

            modelo_esperado = _extrair_modelo_do_rotulo(rotulo_esperado)
            modelo_detectado = str(resultado.get('tipo', '')).strip().lower() or None
            modelo_correto = comparar_modelo_com_rotulo(modelo_detectado, rotulo_esperado)
            if modelo_correto is True:
                classificacoes_modelo_corretas += 1
            elif modelo_correto is False:
                classificacoes_modelo_erradas += 1

            padrao = "mercosul" if modelo_detectado == "mercosul" else "antigo" if modelo_detectado in {"renavam", "antigo"} else "mercosul"
            validacao_bruta = validar_placa(placa_bruta, padrao=padrao)
            placa_corrigida = corrigir_placa(placa_bruta, padrao=padrao)
            passou_somente_por_regex = bool(resultado.get('valida')) and validacao_bruta is False and placa_corrigida is not False
            if passou_somente_por_regex:
                placas_so_apos_regex += 1
            if not resultado.get('valida') and placa_corrigida is False:
                placas_nao_passariam_mesmo_com_regex += 1

            if correto:
                acertos_ocr += 1
                status_comparacao = "CORRETO ✓"
            else:
                erros_ocr += 1
                status_comparacao = "INCORRETO ✗"

            # Exibir resultados na tela
            print("\n** Resultados da detecção.")
            print(f"   - Placa detectada: {placa_predita}")
            print(f"   - Rótulo esperado: {rotulo_esperado}")
            print(f"   - OCR: {status_comparacao}")
            print(f"   - Confiança de detecção: {resultado['confianca']['deteccao_placa']:.2%}")

            print("\n** Resultados da classificação do tipo de placa.")
            print(f"   - Tipo detectado: {resultado['tipo']}")
            print(f"   - Classificação via: {resultado['metodo_classificacao']}")
            print(f"   - Modelo esperado: {_formatar_modelo(modelo_esperado)}")
            print(f"   - Modelo detectado: {_formatar_modelo(modelo_detectado)}")
            print(f"   - Comparação de modelo: {'CORRETO ✓' if modelo_correto is True else ('INCORRETO ✗' if modelo_correto is False else 'N/A')}")
            print(f"   - Confiança de classificação: {resultado['confianca']['classificacao']:.2%}")

            print("\n** Resultados da leitura de caracteres.")
            print(f"   - Placa bruta (OCR): {placa_bruta}")
            print(f"   - Placa lida: {placa_predita}")
            print(f"   - Confiança de caracteres: {resultado['confianca']['caracteres_media']:.2%}")

            print("\n** Impacto do Regex.")
            print(f"   - Válida (Regex): {'Sim ✓' if resultado['valida'] else 'Não ✗'}")
            print(f"   - Passou apenas por correção do regex: {'Sim ✓' if passou_somente_por_regex else 'Não ✗'}")
            print(f"   - Validação bruta sem correção: {'Sim ✓' if validacao_bruta is not False else 'Não ✗'}")

            print("\n** Avaliação completa do pipeline end-to-end.")
            print(f"   - Status final: {status_comparacao}")
            print(f"   - Comparação de modelo: {'CORRETO ✓' if modelo_correto is True else ('INCORRETO ✗' if modelo_correto is False else 'N/A')}")

            # Salvar comparativo no dicionário de resultados
            resultado['imagem'] = imagem_nome
            resultado['rotulo_esperado'] = rotulo_esperado
            resultado['acerto_ocr'] = correto
            resultado['comparacao_modelo'] = modelo_correto
            resultado['passou_somente_por_regex'] = passou_somente_por_regex
            resultado['status'] = 'sucesso'
            resultados.append(resultado)

            sucessos += 1
            if resultado['valida']:
                placas_validas += 1
            else:
                placas_invalidas += 1

        except PlacaForaDoCarroException as e:
            print(f"Placa fora do carro: {e}")
            placas_fora_carro += 1
            falhas += 1
            resultados.append({
                'imagem': imagem_nome,
                'rotulo_esperado': rotulo_esperado,
                'acerto_ocr': False,
                'status': 'placa_fora_carro',
                'erro': str(e)
            })

        except ValueError as e:
            print(f"Erro de detecção: {e}")
            erros_deteccao += 1
            falhas += 1
            resultados.append({
                'imagem': imagem_nome,
                'rotulo_esperado': rotulo_esperado,
                'acerto_ocr': False,
                'status': 'erro_deteccao',
                'erro': str(e)
            })

        except Exception as e:
            print(f"Erro inesperado: {e}")
            falhas += 1
            resultados.append({
                'imagem': imagem_nome,
                'rotulo_esperado': rotulo_esperado,
                'acerto_ocr': False,
                'status': 'erro_geral',
                'erro': str(e)
            })

    tempo_total_s = time.perf_counter() - inicio_lote
    latencia_media_ms = (tempo_total_s / total * 1000.0) if total > 0 else 0.0

    pct_sucessos = (sucessos / total * 100) if total > 0 else 0.0
    pct_falhas = (falhas / total * 100) if total > 0 else 0.0
    pct_acertos_ocr = (acertos_ocr / total * 100) if total > 0 else 0.0
    pct_erros_ocr = (erros_ocr / total * 100) if total > 0 else 0.0
    pct_placas_validas = (placas_validas / sucessos * 100) if sucessos > 0 else 0.0

    # Resumo final
    print("\n" + "=" * 80)
    print("** Avaliação completa do pipeline end-to-end.")
    print("=" * 80)
    print(f"Total de imagens: {total}")
    print(f"Sucessos na detecção carro-placa: {sucessos} ({pct_sucessos:.1f}%)")
    print(f"Falhas na detecção: {falhas} ({pct_falhas:.1f}%)")
    print(f"Tempo total: {tempo_total_s:.2f} s ({latencia_media_ms:.1f} ms/img)")
    print("-" * 80)
    print(f"** Resultados da detecção.**")
    print(f"   - Acertos de OCR (Predito == Esperado): {acertos_ocr} ({pct_acertos_ocr:.1f}%)")
    print(f"   - Erros de OCR: {erros_ocr} ({pct_erros_ocr:.1f}%)")
    print("-" * 80)
    print(f"** Resultados da classificação do tipo de placa.**")
    print(f"   - Classificações de modelo corretas: {classificacoes_modelo_corretas}")
    print(f"   - Classificações de modelo incorretas: {classificacoes_modelo_erradas}")
    print("-" * 80)
    print(f"** Resultados da leitura de caracteres.**")
    print(f"   - Placas válidas no Regex: {placas_validas} ({pct_placas_validas:.1f}% dos sucessos)")
    print(f"   - Placas inválidas no Regex: {placas_invalidas}")
    print("-" * 80)
    print(f"** Impacto do Regex.**")
    print(f"   - Placas que passaram apenas por correção do regex: {placas_so_apos_regex}")
    print(f"   - Placas que não passariam mesmo com correção do regex: {placas_nao_passariam_mesmo_com_regex}")
    print(f"   - Placas fora do carro: {placas_fora_carro}")
    print(f"   - Erros de detecção: {erros_deteccao}")
    print("=" * 80)

    if gerar_arquivo_resultados:
        salvar_resultados(resultados)
    return resultados


def salvar_resultados(resultados, arquivo_saida="resultados_pipeline_modelo.json"):
    """Salva os resultados do processamento em um arquivo JSON"""
    try:
        with open(arquivo_saida, 'w', encoding='utf-8') as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)
        print(f"\nResultados completos salvos em: {arquivo_saida}")
    except Exception as e:
        print(f"\nErro ao salvar resultados: {e}")


def processar_imagem_unica(
    caminho_imagem,
    caminho_rotulos="./Dataset/dataset_rotulos.json",
    debug_preprocessamento=False,
    usar_classificacao_cor=False,
    formato_modelo=None,
    device=None,
    modo_embarcado=False,
    imgsz_deteccao=640,
    imgsz_classificacao=320,
    imgsz_ocr=640,
):
    """Processa uma única imagem e compara com o rótulo"""
    print(f"🔍 Processando imagem: {caminho_imagem}")
    print("=" * 80)

    nome_arquivo = os.path.basename(caminho_imagem)
    rotulos = carregar_rotulos(caminho_rotulos)
    rotulo_esperado = rotulos.get(nome_arquivo, None)

    try:
        resultado = processar_placa(
            caminho_imagem,
            salvar_crop=not modo_embarcado,
            debug_preprocessamento=debug_preprocessamento,
            usar_classificacao_cor=usar_classificacao_cor,
            indice_saida=1,
            modo_embarcado=modo_embarcado,
            formato_modelo=formato_modelo,
            device=device,
            imgsz_deteccao=imgsz_deteccao,
            imgsz_classificacao=imgsz_classificacao,
            imgsz_ocr=imgsz_ocr,
        )

        placa_predita = resultado['placa']
        placa_bruta = resultado.get('placa_bruta', placa_predita)
        correto = comparar_placa_com_rotulo(placa_predita, rotulo_esperado)

        resultado['rotulo_esperado'] = rotulo_esperado
        resultado['acerto_ocr'] = correto

        print("\nPROCESSAMENTO CONCLUÍDO!")
        print("=" * 80)
        if placa_bruta != placa_predita:
            print(f"Placa Bruta OCR:  {placa_bruta}")
        print(f"Placa Predita:    {placa_predita}")
        print(f"Rótulo Esperado:  {rotulo_esperado}")
        print(f"Resultado:        {'CORRETO ✓' if correto else 'INCORRETO ✗'}")
        print("=" * 80)
        print(json.dumps(resultado, indent=2, ensure_ascii=False))

        return resultado

    except PlacaForaDoCarroException as e:
        print(f"\nPLACA FORA DO CARRO\nErro: {e}")
    except ValueError as e:
        print(f"\nERRO DE DETECÇÃO\nErro: {e}")
    except Exception as e:
        print(f"\nERRO INESPERADO\nErro: {e}")
        import traceback
        traceback.print_exc()


def criar_parser():
    parser = argparse.ArgumentParser(
        description="CLI de execução e avaliação em lote do ANPRPipeline."
    )
    parser.add_argument(
        "--lote",
        action="store_true",
        help="Executa avaliação em lote no diretório de teste (sem menu interativo).",
    )
    parser.add_argument(
        "--imagem",
        default=None,
        help="Caminho de uma imagem única para processar.",
    )
    parser.add_argument(
        "--diretorio",
        default="Dataset/Test",
        help="Diretório das imagens de avaliação em lote (padrão: Dataset/Test).",
    )
    parser.add_argument(
        "--rotulos",
        default="./Dataset/dataset_rotulos.json",
        help="Caminho para o JSON de rótulos (padrão: ./Dataset/dataset_rotulos.json).",
    )
    parser.add_argument(
        "--limite",
        type=int,
        default=None,
        help="Limita a quantidade de imagens processadas no lote.",
    )
    parser.add_argument(
        "--formato",
        choices=["pt", "onnx", "engine", "ncnn", ".pt", ".onnx", ".engine", "_ncnn_model"],
        default=None,
        help="Formato dos pesos utilizados pelo pipeline (padrão: .pt).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo de inferência repassado ao YOLO (ex.: cpu, 0).",
    )
    parser.add_argument(
        "--cor",
        action="store_true",
        help="Usa classificação por cor HSV com fallback YOLO em vez de YOLO direto.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Salva imagens de debug do pré-processamento em crops_debug/.",
    )
    parser.add_argument(
        "--modo-embarcado",
        action="store_true",
        help="Desativa todo I/O de disco (crops, debug e saídas runs/ do YOLO).",
    )
    parser.add_argument(
        "--salvar-json",
        action="store_true",
        help="Salva resultados_pipeline_modelo.json ao final do lote.",
    )
    parser.add_argument(
        "--imgsz-deteccao",
        type=int,
        default=640,
        help="Resolução de entrada da etapa de detecção de placas (padrão: 640).",
    )
    parser.add_argument(
        "--imgsz-classificacao",
        type=int,
        default=320,
        help="Resolução de entrada da etapa de classificação Mercosul/Antigo (padrão: 320).",
    )
    parser.add_argument(
        "--imgsz-ocr",
        type=int,
        default=640,
        help="Resolução de entrada da etapa de OCR de caracteres (padrão: 640).",
    )
    return parser


def _executar_menu_interativo():
    print("PIPELINE DE DETECÇÃO E LEITURA DE PLACAS VEICULARES")
    print("=" * 80)
    print()

    print("Método de classificação Mercosul/Antigo:")
    print("  A - Modelo YOLO (padrão)")
    print("  B - Histograma de cor (faixa azul, sem GPU, mais rápido)")
    print()
    metodo = input("Escolha o método (A ou B) [A]: ").strip().upper()
    usar_cor = metodo == "B"

    formato_input = input("Formato dos modelos (pt, onnx, engine, ncnn) [pt]: ").strip()
    formato_modelo = formato_input or None
    device_input = input("Dispositivo YOLO (ex.: cpu, 0) [auto]: ").strip()
    device = device_input or None

    print()
    print("Escolha uma opção:")
    print("1 - Processar todas as imagens do diretório Dataset/Test")
    print("2 - Processar apenas as primeiras 10 imagens")
    print("3 - Processar uma imagem específica")
    print("4 - Processar com DEBUG (salvar imagens pré-processadas)")
    print()

    opcao = input("Digite o número da opção (1, 2, 3 ou 4): ").strip()

    if opcao == "1":
        print("\nProcessando todas as imagens...\n")
        processar_diretorio_teste(
            usar_classificacao_cor=usar_cor,
            formato_modelo=formato_modelo,
            device=device,
        )

    elif opcao == "2":
        print("\nProcessando primeiras 10 imagens...\n")
        processar_diretorio_teste(
            limite=10,
            usar_classificacao_cor=usar_cor,
            formato_modelo=formato_modelo,
            device=device,
        )

    elif opcao == "3":
        caminho = input("\nDigite o caminho completo da imagem: ").strip()
        if os.path.exists(caminho):
            processar_imagem_unica(
                caminho,
                usar_classificacao_cor=usar_cor,
                formato_modelo=formato_modelo,
                device=device,
            )
        else:
            print(f"Erro: Arquivo '{caminho}' não encontrado!")

    elif opcao == "4":
        print("\nMODO DEBUG ATIVADO - Salvando imagens pré-processadas\n")
        limite_str = input("Quantas imagens processar? (vazio = todas): ").strip()
        limite = int(limite_str) if limite_str else None
        processar_diretorio_teste(
            limite=limite,
            debug_preprocessamento=True,
            usar_classificacao_cor=usar_cor,
            formato_modelo=formato_modelo,
            device=device,
        )
        print("\nImagens pré-processadas salvas em: crops_debug/")

    else:
        print("Opção inválida!")


def main(argv=None):
    if argv is None and len(sys.argv) <= 1:
        _executar_menu_interativo()
        return 0

    parser = criar_parser()
    args = parser.parse_args(argv)

    if args.imagem is not None:
        if not os.path.exists(args.imagem):
            print(f"Erro: Arquivo '{args.imagem}' não encontrado!", file=sys.stderr)
            return 1
        processar_imagem_unica(
            args.imagem,
            caminho_rotulos=args.rotulos,
            debug_preprocessamento=args.debug,
            usar_classificacao_cor=args.cor,
            formato_modelo=args.formato,
            device=args.device,
            modo_embarcado=args.modo_embarcado,
            imgsz_deteccao=args.imgsz_deteccao,
            imgsz_classificacao=args.imgsz_classificacao,
            imgsz_ocr=args.imgsz_ocr,
        )
        return 0

    processar_diretorio_teste(
        diretorio_test=args.diretorio,
        caminho_rotulos=args.rotulos,
        limite=args.limite,
        debug_preprocessamento=args.debug,
        usar_classificacao_cor=args.cor,
        gerar_arquivo_resultados=args.salvar_json,
        formato_modelo=args.formato,
        device=args.device,
        modo_embarcado=args.modo_embarcado,
        imgsz_deteccao=args.imgsz_deteccao,
        imgsz_classificacao=args.imgsz_classificacao,
        imgsz_ocr=args.imgsz_ocr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())