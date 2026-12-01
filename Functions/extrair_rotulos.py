import json
import os


def _normalizar_modelo(tipo_placa):
    if not tipo_placa:
        return None
    if isinstance(tipo_placa, list):
        return [_normalizar_modelo(t) for t in tipo_placa]

    tipo = str(tipo_placa).strip().lower()
    if tipo in {"mercosul", "piv"}:
        return "mercosul"
    if tipo in {"antigo", "renavam"}:
        return "antigo"
    return tipo


def _extrair_placa_existente(valor):
    if isinstance(valor, dict):
        if "placa" in valor:
            return valor["placa"]
        if "valor" in valor:
            return valor["valor"]
    return valor


def _extrair_modelo_existente(valor):
    if isinstance(valor, dict):
        modelo = valor.get("modelo")
        if modelo:
            return _normalizar_modelo(modelo)
    return None


def gerar_dataset_a_partir_do_main():
    print("Lendo os resultados que o main.py já processou...")

    try:
        with open("resultados_pipeline_modelo.json", "r", encoding="utf-8") as f:
            resultados_completos = json.load(f)
    except FileNotFoundError:
        print("Arquivo 'resultados_pipeline_modelo.json' não encontrado.")
        print("Execute o main.py com a exportação habilitada antes de rodar este script.")
        return

    caminho_dataset = "./Dataset/dataset_rotulos.json"
    dataset_existente = {}

    if os.path.exists(caminho_dataset):
        try:
            with open(caminho_dataset, "r", encoding="utf-8") as f:
                dataset_existente = json.load(f)
        except Exception as e:
            print(f"Não foi possível ler o dataset existente: {e}. Será criado do zero.")
            dataset_existente = {}

    if dataset_existente:
        backup_path = "./Dataset/dataset_rotulos_backup.json"
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(dataset_existente, f, indent=4, ensure_ascii=False)
        print(f"Backup salvo em '{backup_path}'.")

    dataset_atualizado = {}

    for item in resultados_completos:
        nome_imagem = item.get("imagem")
        if not nome_imagem:
            continue

        status = item.get("status")
        tipo_placa = item.get("tipo")
        modelo = _normalizar_modelo(tipo_placa)
        dados_anteriores = dataset_existente.get(nome_imagem)

        placa_existente = _extrair_placa_existente(dados_anteriores)
        modelo_existente = _extrair_modelo_existente(dados_anteriores)

        if status == "sucesso":
            placa_final = placa_existente if placa_existente not in (None, "", False) else (item.get("placa") or item.get("valida") or "")
            modelo_final = modelo or modelo_existente
        else:
            placa_final = placa_existente if placa_existente not in (None, "", False) else f"ERRO_{status.upper()}"
            modelo_final = modelo_existente

        dataset_atualizado[nome_imagem] = {
            "placa": placa_final,
            "modelo": modelo_final,
        }

    for nome_imagem, valor in dataset_existente.items():
        if nome_imagem not in dataset_atualizado:
            dataset_atualizado[nome_imagem] = {
                "placa": _extrair_placa_existente(valor),
                "modelo": _extrair_modelo_existente(valor),
            }

    with open(caminho_dataset, "w", encoding="utf-8") as f:
        json.dump(dataset_atualizado, f, indent=4, ensure_ascii=False)

    print(f"\n[SUCESSO] Arquivo 'dataset_rotulos.json' atualizado com {len(dataset_atualizado)} imagens!")
    print("Agora você só precisa abrir esse arquivo e conferir a placa e o modelo associado.")


if __name__ == "__main__":
    gerar_dataset_a_partir_do_main()