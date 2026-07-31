import json

def gerar_dataset_a_partir_do_main():
    print("Lendo os resultados que o main.py já processou...")
    
    try:
        # Lê o JSON gerado pela opção 1 do seu main.py
        with open("resultados_pipeline_modelo.json", "r", encoding="utf-8") as f:
            resultados_completos = json.load(f)
    except FileNotFoundError:
        print("Arquivo 'resultados_pipeline_modelo.json' não encontrado.")
        print("Por favor, rode seu main.py (Opção 1) primeiro para gerar os resultados.")
        return

    dataset_simples = {}

    for item in resultados_completos:
        nome_imagem = item.get("imagem")
        status = item.get("status")
        
        if status == "sucesso":
            # Pega a string da placa gerada pelo OCR que acertou 75%
            dataset_simples[nome_imagem] = item.get("valida", "")
        else:
            # Se a placa estava fora do carro ou deu erro de detecção
            dataset_simples[nome_imagem] = f"ERRO_{status.upper()}"

    # Salva no formato limpo para você revisar
    with open("dataset_rotulos.json", "w", encoding="utf-8") as f:
        json.dump(dataset_simples, f, indent=4, ensure_ascii=False)

    print(f"\n[SUCESSO] Arquivo 'dataset_rotulos.json' gerado com {len(dataset_simples)} imagens!")
    print("Agora você só precisa abrir esse arquivo menor e corrigir as strings olhando as imagens.")

if __name__ == "__main__":
    gerar_dataset_a_partir_do_main()