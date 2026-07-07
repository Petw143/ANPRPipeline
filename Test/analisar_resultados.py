"""
Análise comparativa dos resultados do pipeline com modelo YOLO vs Histograma
"""
import json
from collections import Counter
from typing import Dict, List, Any

def carregar_json(caminho: str) -> List[Dict]:
    """Carrega arquivo JSON"""
    with open(caminho, 'r', encoding='utf-8') as f:
        return json.load(f)


def _get_conf(registro: Dict, chave: str, default: float = 0.0) -> float:
    """Retorna de forma segura o valor de confiança dentro da chave 'confianca'.

    Evita KeyError caso a estrutura mude no pipeline.json.
    """
    try:
        return float(registro.get('confianca', {}).get(chave, default))
    except (TypeError, ValueError):
        return float(default)

def analisar_resultados(dados: List[Dict], metodo: str) -> Dict[str, Any]:
    """Analisa resultados de um método"""
    
    # Contadores gerais
    total_imagens = len(dados)
    sucessos = [r for r in dados if r.get('status') == 'sucesso']
    erros = [r for r in dados if r.get('status') != 'sucesso']
    
    # Tipos de erro
    erros_tipos = Counter([r.get('status', 'desconhecido') for r in erros])
    
    # Placas válidas e inválidas
    placas_validas = [r for r in sucessos if r.get('valida')]
    placas_invalidas = [r for r in sucessos if not r.get('valida')]
    
    # Análise de caracteres detectados
    chars_detectados = [r.get('caracteres_detectados', 0) for r in sucessos]
    placas_completas = [r for r in sucessos if r.get('caracteres_detectados', 0) == 7]
    placas_parciais = [r for r in sucessos if 0 < r.get('caracteres_detectados', 0) < 7]
    placas_vazias = [r for r in sucessos if r.get('caracteres_detectados', 0) == 0]
    
    # Confiança média
    conf_deteccao = [_get_conf(r, 'deteccao_placa') for r in sucessos]
    conf_classificacao = [_get_conf(r, 'classificacao') for r in sucessos]
    conf_caracteres = [_get_conf(r, 'caracteres_media') for r in sucessos if _get_conf(r, 'caracteres_media') > 0]
    
    # Tipos de placa
    tipos_placa = Counter([r.get('tipo') for r in sucessos])
    
    # Métodos de classificação (para histograma: verificar fallback)
    metodos_class = Counter([r.get('metodo_classificacao') for r in sucessos])
    
    # Pontuação de qualidade OCR (apenas placas completas)
    ocr_alta_confianca = [r for r in placas_completas if _get_conf(r, 'caracteres_media') >= 0.9]
    ocr_media_confianca = [r for r in placas_completas if 0.7 <= _get_conf(r, 'caracteres_media') < 0.9]
    ocr_baixa_confianca = [r for r in placas_completas if _get_conf(r, 'caracteres_media') < 0.7]
    
    return {
        'metodo': metodo,
        'total_imagens': total_imagens,
        'sucessos': len(sucessos),
        'erros': len(erros),
        'taxa_sucesso': len(sucessos) / total_imagens * 100,
        
        'erros_tipos': dict(erros_tipos),
        
        'placas_validas': len(placas_validas),
        'placas_invalidas': len(placas_invalidas),
        'taxa_validas': len(placas_validas) / len(sucessos) * 100 if sucessos else 0,
        
        'placas_completas': len(placas_completas),
        'placas_parciais': len(placas_parciais),
        'placas_vazias': len(placas_vazias),
        
        'chars_media': sum(chars_detectados) / len(chars_detectados) if chars_detectados else 0,
        
        'conf_deteccao_media': sum(conf_deteccao) / len(conf_deteccao) if conf_deteccao else 0,
        'conf_classificacao_media': sum(conf_classificacao) / len(conf_classificacao) if conf_classificacao else 0,
        'conf_caracteres_media': sum(conf_caracteres) / len(conf_caracteres) if conf_caracteres else 0,
        
        'tipos_placa': dict(tipos_placa),
        'metodos_classificacao': dict(metodos_class),
        
        'ocr_alta_conf': len(ocr_alta_confianca),
        'ocr_media_conf': len(ocr_media_confianca),
        'ocr_baixa_conf': len(ocr_baixa_confianca),
        
        # Dados brutos para análise adicional
        'placas_validas_lista': placas_validas,
        'placas_completas_lista': placas_completas,
    }

def comparar_caso_a_caso(modelo_dados: List[Dict], hist_dados: List[Dict]) -> Dict:
    """Compara resultados caso a caso entre os dois métodos"""
    
    comparacao = {
        'diferencas_classificacao': [],
        'diferencas_ocr': [],
        'fallback_histograma': []
    }
    
    # Criar dicionário por imagem
    modelo_dict = {r['imagem']: r for r in modelo_dados if 'imagem' in r}
    hist_dict = {r['imagem']: r for r in hist_dados if 'imagem' in r}
    
    for imagem in modelo_dict.keys():
        if imagem not in hist_dict:
            continue
            
        r_modelo = modelo_dict[imagem]
        r_hist = hist_dict[imagem]
        
        # Verificar se ambos tiveram sucesso
        if r_modelo.get('status') != 'sucesso' or r_hist.get('status') != 'sucesso':
            continue
        
        # Diferenças na classificação
        if r_modelo.get('tipo') != r_hist.get('tipo'):
            comparacao['diferencas_classificacao'].append({
                'imagem': imagem,
                'modelo_tipo': r_modelo.get('tipo'),
                'hist_tipo': r_hist.get('tipo')
            })
        
        # Diferenças no OCR
        if r_modelo.get('placa') != r_hist.get('placa'):
            comparacao['diferencas_ocr'].append({
                'imagem': imagem,
                'modelo_placa': r_modelo.get('placa'),
                'hist_placa': r_hist.get('placa'),
                'modelo_chars': r_modelo.get('caracteres_detectados'),
                'hist_chars': r_hist.get('caracteres_detectados')
            })
        
        # Verificar fallback no histograma
        if 'fallback' in r_hist.get('metodo_classificacao', ''):
            comparacao['fallback_histograma'].append({
                'imagem': imagem,
                'tipo': r_hist.get('tipo')
            })
    
    return comparacao

def imprimir_relatorio(analise_modelo: Dict, analise_hist: Dict, comparacao: Dict):
    """Imprime relatório comparativo completo"""
    
    print("=" * 80)
    print("ANÁLISE COMPARATIVA - MODELO YOLO vs HISTOGRAMA DE COR")
    print("=" * 80)
    print()
    
    # ===== VISÃO GERAL =====
    print("📊 VISÃO GERAL")
    print("-" * 80)
    print(f"{'Métrica':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    print(f"{'Total de imagens':<35} {analise_modelo['total_imagens']:>20} {analise_hist['total_imagens']:>20}")
    print(f"{'Sucessos':<35} {analise_modelo['sucessos']:>20} {analise_hist['sucessos']:>20}")
    print(f"{'Taxa de sucesso':<35} {analise_modelo['taxa_sucesso']:>19.1f}% {analise_hist['taxa_sucesso']:>19.1f}%")
    print()
    
    # ===== ERROS =====
    print("❌ ERROS")
    print("-" * 80)
    print(f"{'Tipo de erro':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    
    todos_erros = set(analise_modelo['erros_tipos'].keys()) | set(analise_hist['erros_tipos'].keys())
    for erro_tipo in sorted(todos_erros):
        modelo_count = analise_modelo['erros_tipos'].get(erro_tipo, 0)
        hist_count = analise_hist['erros_tipos'].get(erro_tipo, 0)
        print(f"{erro_tipo:<35} {modelo_count:>20} {hist_count:>20}")
    print()
    
    # ===== PLACAS VÁLIDAS =====
    print("✅ PLACAS VÁLIDAS")
    print("-" * 80)
    print(f"{'Métrica':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    print(f"{'Placas válidas':<35} {analise_modelo['placas_validas']:>20} {analise_hist['placas_validas']:>20}")
    print(f"{'Placas inválidas':<35} {analise_modelo['placas_invalidas']:>20} {analise_hist['placas_invalidas']:>20}")
    print(f"{'Taxa de válidas':<35} {analise_modelo['taxa_validas']:>19.1f}% {analise_hist['taxa_validas']:>19.1f}%")
    print()
    
    # ===== DETECÇÃO DE CARACTERES =====
    print("🔤 DETECÇÃO DE CARACTERES")
    print("-" * 80)
    print(f"{'Métrica':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    print(f"{'Placas completas (7 chars)':<35} {analise_modelo['placas_completas']:>20} {analise_hist['placas_completas']:>20}")
    print(f"{'Placas parciais (1-6 chars)':<35} {analise_modelo['placas_parciais']:>20} {analise_hist['placas_parciais']:>20}")
    print(f"{'Placas vazias (0 chars)':<35} {analise_modelo['placas_vazias']:>20} {analise_hist['placas_vazias']:>20}")
    print(f"{'Média de caracteres':<35} {analise_modelo['chars_media']:>20.2f} {analise_hist['chars_media']:>20.2f}")
    print()
    
    # ===== CONFIANÇA =====
    print("📈 CONFIANÇA MÉDIA")
    print("-" * 80)
    print(f"{'Métrica':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    print(f"{'Detecção de placa':<35} {analise_modelo['conf_deteccao_media']:>20.3f} {analise_hist['conf_deteccao_media']:>20.3f}")
    print(f"{'Classificação tipo':<35} {analise_modelo['conf_classificacao_media']:>20.3f} {analise_hist['conf_classificacao_media']:>20.3f}")
    print(f"{'OCR caracteres':<35} {analise_modelo['conf_caracteres_media']:>20.3f} {analise_hist['conf_caracteres_media']:>20.3f}")
    print()
    
    # ===== TIPOS DE PLACA =====
    print("🏷️  TIPOS DE PLACA DETECTADOS")
    print("-" * 80)
    print(f"{'Tipo':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    todos_tipos = set(analise_modelo['tipos_placa'].keys()) | set(analise_hist['tipos_placa'].keys())
    for tipo in sorted(todos_tipos):
        modelo_count = analise_modelo['tipos_placa'].get(tipo, 0)
        hist_count = analise_hist['tipos_placa'].get(tipo, 0)
        print(f"{tipo or 'None':<35} {modelo_count:>20} {hist_count:>20}")
    print()
    
    # ===== QUALIDADE OCR =====
    print("🎯 QUALIDADE OCR (apenas placas completas)")
    print("-" * 80)
    print(f"{'Faixa de confiança':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    print(f"{'Alta (≥90%)':<35} {analise_modelo['ocr_alta_conf']:>20} {analise_hist['ocr_alta_conf']:>20}")
    print(f"{'Média (70-90%)':<35} {analise_modelo['ocr_media_conf']:>20} {analise_hist['ocr_media_conf']:>20}")
    print(f"{'Baixa (<70%)':<35} {analise_modelo['ocr_baixa_conf']:>20} {analise_hist['ocr_baixa_conf']:>20}")
    print()
    
    # ===== MÉTODOS CLASSIFICAÇÃO =====
    print("🔧 MÉTODOS DE CLASSIFICAÇÃO")
    print("-" * 80)
    print(f"{'Método':<35} {'Modelo YOLO':>20} {'Histograma':>20}")
    print("-" * 80)
    for metodo in sorted(set(analise_modelo['metodos_classificacao'].keys()) | 
                         set(analise_hist['metodos_classificacao'].keys())):
        modelo_count = analise_modelo['metodos_classificacao'].get(metodo, 0)
        hist_count = analise_hist['metodos_classificacao'].get(metodo, 0)
        print(f"{metodo or 'None':<35} {modelo_count:>20} {hist_count:>20}")
    print()
    
    # ===== COMPARAÇÃO CASO A CASO =====
    print("🔍 COMPARAÇÃO CASO A CASO")
    print("-" * 80)
    
    print(f"\n📌 Diferenças na classificação: {len(comparacao['diferencas_classificacao'])}")
    if comparacao['diferencas_classificacao']:
        print("\nExemplos:")
        for diff in comparacao['diferencas_classificacao'][:5]:
            print(f"  • {diff['imagem']}")
            print(f"    - Modelo: {diff['modelo_tipo']}")
            print(f"    - Histograma: {diff['hist_tipo']}")
    
    print(f"\n📌 Diferenças no OCR: {len(comparacao['diferencas_ocr'])}")
    if comparacao['diferencas_ocr']:
        print("\nExemplos:")
        for diff in comparacao['diferencas_ocr'][:5]:
            print(f"  • {diff['imagem']}")
            print(f"    - Modelo: '{diff['modelo_placa']}' ({diff['modelo_chars']} chars)")
            print(f"    - Histograma: '{diff['hist_placa']}' ({diff['hist_chars']} chars)")
    
    print(f"\n📌 Fallback para modelo (histograma): {len(comparacao['fallback_histograma'])}")
    if comparacao['fallback_histograma']:
        tipos_fallback = Counter([f['tipo'] for f in comparacao['fallback_histograma']])
        print(f"\n  Tipos após fallback:")
        for tipo, count in tipos_fallback.items():
            print(f"    - {tipo}: {count}")
    
    print()
    
    # ===== CONCLUSÕES =====
    print("=" * 80)
    print("💡 CONCLUSÕES")
    print("=" * 80)
    
    print(f"\n1. Placas válidas detectadas:")
    print(f"   - Modelo YOLO: {analise_modelo['placas_validas']} ({analise_modelo['taxa_validas']:.1f}%)")
    print(f"   - Histograma: {analise_hist['placas_validas']} ({analise_hist['taxa_validas']:.1f}%)")
    
    if analise_modelo['placas_completas'] == analise_hist['placas_completas']:
        print(f"\n2. Detecção de caracteres:")
        print(f"   ✅ Ambos detectaram {analise_modelo['placas_completas']} placas completas (idêntico)")
        print(f"   → O OCR está funcionando de forma consistente")
    else:
        diff = analise_hist['placas_completas'] - analise_modelo['placas_completas']
        print(f"\n2. Detecção de caracteres:")
        print(f"   {'✅' if diff > 0 else '⚠️'} Histograma detectou {abs(diff)} placas {'a mais' if diff > 0 else 'a menos'}")
    
    print(f"\n3. Classificação de tipo:")
    if len(comparacao['diferencas_classificacao']) == 0:
        print(f"   ✅ Ambos classificaram identicamente todas as {analise_modelo['sucessos']} placas")
    else:
        print(f"   ⚠️ Diferenças em {len(comparacao['diferencas_classificacao'])} placas")
        print(f"   → Verificar casos específicos listados acima")
    
    if comparacao['fallback_histograma']:
        pct_fallback = len(comparacao['fallback_histograma']) / analise_hist['sucessos'] * 100
        print(f"\n4. Fallback do histograma:")
        print(f"   ℹ️  Ocorreu em {len(comparacao['fallback_histograma'])} casos ({pct_fallback:.1f}%)")
        print(f"   → Histograma não tinha confiança suficiente (<80%)")
    
    print(f"\n5. Problema principal identificado:")
    print(f"   ⚠️ Modelo de detecção de placas/carros:")
    print(f"      - {analise_modelo['erros_tipos'].get('placa_fora_carro', 0)} placas fora do carro")
    print(f"      - {analise_modelo['erros_tipos'].get('sem_deteccao', 0)} sem detecção")
    print(f"      - {analise_modelo['placas_vazias']} placas detectadas mas sem caracteres")
    print(f"   → Re-treinar modelo de detecção pode melhorar significativamente")
    
    print()
    print("=" * 80)

def main():
    """Função principal"""
    
    print("Carregando resultados...")
    modelo_dados = carregar_json('resultados_pipeline_modelo.json')
    hist_dados = carregar_json('resultados_pipeline_histograma.json')
    
    print("Analisando resultados do modelo YOLO...")
    analise_modelo = analisar_resultados(modelo_dados, "Modelo YOLO")
    
    print("Analisando resultados do histograma...")
    analise_hist = analisar_resultados(hist_dados, "Histograma de Cor")
    
    print("Comparando caso a caso...")
    comparacao = comparar_caso_a_caso(modelo_dados, hist_dados)
    
    print("\n")
    imprimir_relatorio(analise_modelo, analise_hist, comparacao)
    
    # Exportar lista de placas válidas
    print("\n📋 Exportando listas de placas válidas...")
    
    with open('placas_validas_modelo.txt', 'w', encoding='utf-8') as f:
        f.write("PLACAS VÁLIDAS - MODELO YOLO\n")
        f.write("=" * 80 + "\n\n")
        for p in analise_modelo['placas_validas_lista']:
            f.write(f"{p['placa']:10} | {p['imagem']}\n")
    
    with open('placas_validas_histograma.txt', 'w', encoding='utf-8') as f:
        f.write("PLACAS VÁLIDAS - HISTOGRAMA\n")
        f.write("=" * 80 + "\n\n")
        for p in analise_hist['placas_validas_lista']:
            f.write(f"{p['placa']:10} | {p['imagem']}\n")
    
    print("✅ Listas exportadas: placas_validas_modelo.txt e placas_validas_histograma.txt")

if __name__ == '__main__':
    main()
