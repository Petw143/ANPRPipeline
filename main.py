"""
Script principal para testar o pipeline de detecção e leitura de placas
Processa imagens do diretório Dataset/Test e compara os resultados com dataset_rotulos.json
"""

import os
import json
from pathlib import Path
from pipeline import processar_placa, PlacaForaDoCarroException


def carregar_rotulos(caminho_rotulos="dataset_rotulos.json"):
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


def comparar_placa_com_rotulo(placa_obtida, rotulo_esperado):
    """
    Compara a placa obtida no pipeline com o rótulo esperado do dataset.
    Suporta strings únicas, listas de strings e valores nulos/false.
    """
    if not rotulo_esperado:
        return False

    placa_limpa = placa_obtida.upper().strip()

    # Caso 1: Rótulo é uma lista de strings
    if isinstance(rotulo_esperado, list):
        rotulos_limpos = [r.upper().strip() for r in rotulo_esperado if isinstance(r, str)]
        return placa_limpa in rotulos_limpos

    # Caso 2: Rótulo é uma string única
    if isinstance(rotulo_esperado, str):
        return placa_limpa == rotulo_esperado.upper().strip()

    return False


def processar_diretorio_teste(
    diretorio_test="Dataset/Test",
    caminho_rotulos="dataset_rotulos.json",
    limite=None,
    debug_preprocessamento=False,
    usar_classificacao_cor=False
):
    """
    Processa todas as imagens do diretório de teste e compara com os rótulos.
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

    print(f"Encontradas {len(imagens)} imagens para processar\n")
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

    resultados = []

    for idx, imagem_nome in enumerate(imagens, 1):
        caminho_completo = os.path.join(diretorio_test, imagem_nome)
        rotulo_esperado = rotulos.get(imagem_nome, None)

        print(f"\n[{idx}/{total}] Processando: {imagem_nome}")
        print("-" * 80)

        try:
            resultado = processar_placa(
                caminho_completo,
                salvar_crop=True,
                debug_preprocessamento=debug_preprocessamento,
                usar_classificacao_cor=usar_classificacao_cor,
                indice_saida=idx
            )

            placa_predita = resultado['placa']
            correto = comparar_placa_com_rotulo(placa_predita, rotulo_esperado)

            if correto:
                acertos_ocr += 1
                status_comparacao = "CORRETO ✓"
            else:
                erros_ocr += 1
                status_comparacao = "INCORRETO ✗"

            # Exibir resultados na tela
            print(f"   Placa Predita: {placa_predita}")
            print(f"   Rótulo Esperado: {rotulo_esperado}")
            print(f"   Comparação: {status_comparacao}")
            print(f"   Tipo: {resultado['tipo']}")
            print(f"   Classificação via: {resultado['metodo_classificacao']}")
            print(f"   Válida (Regex): {'Sim ✓' if resultado['valida'] else 'Não ✗'}")
            print(f"   Confiança Detecção: {resultado['confianca']['deteccao_placa']:.2%}")
            print(f"   Confiança Classificação: {resultado['confianca']['classificacao']:.2%}")
            print(f"   Confiança Caracteres: {resultado['confianca']['caracteres_media']:.2%}")

            # Salvar comparativo no dicionário de resultados
            resultado['imagem'] = imagem_nome
            resultado['rotulo_esperado'] = rotulo_esperado
            resultado['acerto_ocr'] = correto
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

    # Resumo final
    print("\n" + "=" * 80)
    print("RESUMO DO PROCESSAMENTO E AVALIAÇÃO DE OCR")
    print("=" * 80)
    print(f"Total de imagens: {total}")
    print(f"Sucessos na detecção carro-placa: {sucessos} ({sucessos/total*100:.1f}%)")
    print(f"Falhas na detecção: {falhas} ({falhas/total*100:.1f}%)")
    print("-" * 80)
    print(f"🎯 Acertos de OCR (Predito == Esperado): {acertos_ocr} ({acertos_ocr/total*100:.1f}%)")
    print(f"❌ Erros de OCR: {erros_ocr} ({erros_ocr/total*100:.1f}%)")
    print("-" * 80)
    print(f"Placas válidas no Regex: {placas_validas} ({placas_validas/sucessos*100:.1f}% dos sucessos)")
    print(f"Placas inválidas no Regex: {placas_invalidas}")
    print(f"Placas fora do carro: {placas_fora_carro}")
    print(f"Erros de detecção: {erros_deteccao}")
    print("=" * 80)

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


def processar_imagem_unica(caminho_imagem, caminho_rotulos="dataset_rotulos.json", debug_preprocessamento=False, usar_classificacao_cor=False):
    """Processa uma única imagem e compara com o rótulo"""
    print(f"🔍 Processando imagem: {caminho_imagem}")
    print("=" * 80)

    nome_arquivo = os.path.basename(caminho_imagem)
    rotulos = carregar_rotulos(caminho_rotulos)
    rotulo_esperado = rotulos.get(nome_arquivo, None)

    try:
        resultado = processar_placa(
            caminho_imagem,
            salvar_crop=True,
            debug_preprocessamento=debug_preprocessamento,
            usar_classificacao_cor=usar_classificacao_cor,
            indice_saida=1
        )

        placa_predita = resultado['placa']
        correto = comparar_placa_com_rotulo(placa_predita, rotulo_esperado)

        resultado['rotulo_esperado'] = rotulo_esperado
        resultado['acerto_ocr'] = correto

        print("\nPROCESSAMENTO CONCLUÍDO!")
        print("=" * 80)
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


if __name__ == "__main__":
    print("PIPELINE DE DETECÇÃO E LEITURA DE PLACAS VEICULARES")
    print("=" * 80)
    print()

    print("Método de classificação Mercosul/Antigo:")
    print("  A - Modelo YOLO (padrão)")
    print("  B - Histograma de cor (faixa azul, sem GPU, mais rápido)")
    print()
    metodo = input("Escolha o método (A ou B) [A]: ").strip().upper()
    usar_cor = metodo == "B"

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
        processar_diretorio_teste(usar_classificacao_cor=usar_cor)

    elif opcao == "2":
        print("\nProcessando primeiras 10 imagens...\n")
        processar_diretorio_teste(limite=10, usar_classificacao_cor=usar_cor)

    elif opcao == "3":
        caminho = input("\nDigite o caminho completo da imagem: ").strip()
        if os.path.exists(caminho):
            processar_imagem_unica(caminho, usar_classificacao_cor=usar_cor)
        else:
            print(f"Erro: Arquivo '{caminho}' não encontrado!")

    elif opcao == "4":
        print("\nMODO DEBUG ATIVADO - Salvando imagens pré-processadas\n")
        limite_str = input("Quantas imagens processar? (vazio = todas): ").strip()
        limite = int(limite_str) if limite_str else None
        processar_diretorio_teste(limite=limite, debug_preprocessamento=True, usar_classificacao_cor=usar_cor)
        print("\nImagens pré-processadas salvas em: crops_debug/")

    else:
        print("Opção inválida!")