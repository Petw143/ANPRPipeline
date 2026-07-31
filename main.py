"""
Script principal para testar o pipeline de detecção e leitura de placas
Processa imagens do diretório Dataset/Test e exibe os resultados
"""

import os
import json
from pathlib import Path
from pipeline import processar_placa, PlacaForaDoCarroException


def processar_diretorio_teste(diretorio_test="Dataset/Test", limite=None, debug_preprocessamento=False, usar_classificacao_cor=False):
    """
    Processa todas as imagens do diretório de teste
    
    Args:
        diretorio_test: Caminho para o diretório com imagens de teste
        limite: Número máximo de imagens para processar (None = todas)
        debug_preprocessamento: Se True, salva imagens pré-processadas para debug
        usar_classificacao_cor: Se True, usa histograma (faixa azul) em vez do modelo YOLO
    """
    # Verificar se o diretório existe
    if not os.path.exists(diretorio_test):
        print(f"Erro: Diretório '{diretorio_test}' não encontrado!")
        return
    
    # ======================================================================
    # ORDEM DAS IMAGENS
    #
    # Aqui eu ordeno explicitamente os arquivos antes de mandar para o
    # pipeline, para o processamento ficar previsível e fácil de comparar.
    # Se depois você quiser voltar ao comportamento original, basta comentar
    # este bloco inteiro e voltar para a versão com os.listdir direto.
    # ======================================================================
    extensoes_validas = ('.jpg', '.jpeg', '.png')
    imagens = sorted(
        [
            f for f in os.listdir(diretorio_test)
            if f.lower().endswith(extensoes_validas)
        ],
        key=lambda nome: int(Path(nome).stem),
    )
    
    if not imagens:
        print(f"Nenhuma imagem encontrada em '{diretorio_test}'")
        return
    
    # Aplicar limite se especificado
    if limite:
        imagens = imagens[:limite]
    
    print(f"Encontradas {len(imagens)} imagens para processar\n")
    print("=" * 80)
    
    # Contadores de resultados
    total = len(imagens)
    sucessos = 0
    falhas = 0
    placas_validas = 0
    placas_invalidas = 0
    erros_deteccao = 0
    placas_fora_carro = 0
    
    resultados = []
    
    # Processar cada imagem
    for idx, imagem_nome in enumerate(imagens, 1):
        caminho_completo = os.path.join(diretorio_test, imagem_nome)
        
        print(f"\n[{idx}/{total}] Processando: {imagem_nome}")
        print("-" * 80)
        
        try:
            # Processar a imagem (salvar crop e debug se solicitado)
            resultado = processar_placa(
                caminho_completo, 
                salvar_crop=True,
                debug_preprocessamento=debug_preprocessamento,
                usar_classificacao_cor=usar_classificacao_cor,
                indice_saida=idx
            )
            
            # Exibir resultado
            print(f"   Placa detectada: {resultado['valida'] if resultado['valida'] else resultado['placa']}")
            print(f"   Tipo: {resultado['tipo']}")
            print(f"   Classificação via: {resultado['metodo_classificacao']}")
            print(f"   Válida: {'Sim ✓' if resultado['valida'] else 'Não ✗'}")
            print(f"   Confiança Detecção: {resultado['confianca']['deteccao_placa']:.2%}")
            print(f"   Confiança Classificação: {resultado['confianca']['classificacao']:.2%}")
            print(f"   Confiança Caracteres: {resultado['confianca']['caracteres_media']:.2%}")
            print(f"   Caracteres: {resultado['caracteres_detectados']}")
            
            # Adicionar resultado à lista
            resultado['imagem'] = imagem_nome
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
                'status': 'placa_fora_carro',
                'erro': str(e)
            })
            
        except ValueError as e:
            print(f"Erro de detecção: {e}")
            erros_deteccao += 1
            falhas += 1
            resultados.append({
                'imagem': imagem_nome,
                'status': 'erro_deteccao',
                'erro': str(e)
            })
            
        except Exception as e:
            print(f"Erro inesperado: {e}")
            falhas += 1
            resultados.append({
                'imagem': imagem_nome,
                'status': 'erro_geral',
                'erro': str(e)
            })
    
    # Exibir estatísticas finais
    print("\n" + "=" * 80)
    print("RESUMO DO PROCESSAMENTO")
    print("=" * 80)
    print(f"Total de imagens: {total}")
    print(f"Sucessos na detecçao carro-placa: {sucessos} ({sucessos/total*100:.1f}%)")
    print(f"Falhas: {falhas} ({falhas/total*100:.1f}%)")
    print()
    print(f"Placas válidas: {placas_validas} ({placas_validas/sucessos*100:.1f}%)")
    print(f"Placas inválidas: {placas_invalidas}")
    print(f"Placas fora do carro: {placas_fora_carro}")
    print(f"Erros de detecção: {erros_deteccao}")
    print("=" * 80)
    
    # Salvar resultados em JSON
    salvar_resultados(resultados)
    
    return resultados


def salvar_resultados(resultados, arquivo_saida="resultados_pipeline_modelo.json"):
    """Salva os resultados do processamento em um arquivo JSON"""
    try:
        with open(arquivo_saida, 'w', encoding='utf-8') as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)
        print(f"\nResultados salvos em: {arquivo_saida}")
    except Exception as e:
        print(f"\nErro ao salvar resultados: {e}")


def processar_imagem_unica(caminho_imagem, debug_preprocessamento=False, usar_classificacao_cor=False):
    """
    Processa uma única imagem e exibe resultado detalhado
    
    Args:
        caminho_imagem: Caminho completo para a imagem
        debug_preprocessamento: Se True, salva imagem pré-processada para debug
        usar_classificacao_cor: Se True, usa histograma (faixa azul) em vez do modelo YOLO
    """
    print(f"🔍 Processando imagem: {caminho_imagem}")
    print("=" * 80)
    
    try:
        resultado = processar_placa(
            caminho_imagem, 
            salvar_crop=True,
            debug_preprocessamento=debug_preprocessamento,
            usar_classificacao_cor=usar_classificacao_cor,
            indice_saida=1
        )
        
        print("\nPROCESSAMENTO CONCLUÍDO COM SUCESSO!")
        print("=" * 80)
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
        print("=" * 80)
        
        return resultado
        
    except PlacaForaDoCarroException as e:
        print(f"\nPLACA FORA DO CARRO")
        print(f"Erro: {e}")
        
    except ValueError as e:
        print(f"\nERRO DE DETECÇÃO")
        print(f"Erro: {e}")
        
    except Exception as e:
        print(f"\nERRO INESPERADO")
        print(f"Erro: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("PIPELINE DE DETECÇÃO E LEITURA DE PLACAS VEICULARES")
    print("=" * 80)
    print()
    
    # Escolher método de classificação
    print("Método de classificação Mercosul/Antigo:")
    print("  A - Modelo YOLO (padrão)")
    print("  B - Histograma de cor (faixa azul, sem GPU, mais rápido)")
    print()
    metodo = input("Escolha o método (A ou B) [A]: ").strip().upper()
    usar_cor = metodo == "B"
    if usar_cor:
        print("\n>> Usando classificação por HISTOGRAMA DE COR")
    else:
        print("\n>> Usando classificação por MODELO YOLO")
    print()
    
    # Opções de execução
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
