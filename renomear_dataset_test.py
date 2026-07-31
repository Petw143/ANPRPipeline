"""
Renomeia os arquivos da pasta Dataset/Test para nomes sequenciais.

Exemplo:
    1.jpg
    2.jpg
    3.jpg

O processo usa dois passos para evitar colisões durante a troca de nomes.
"""

from pathlib import Path
import uuid


PASTA_TESTE = Path("Dataset/Test")


def renomear_arquivos(pasta: Path = PASTA_TESTE) -> None:
    if not pasta.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

    arquivos = sorted([p for p in pasta.iterdir() if p.is_file()])

    if not arquivos:
        print(f"Nenhum arquivo encontrado em {pasta}")
        return

    temporarios = []
    for arquivo in arquivos:
        temporario = pasta / f"__temp__{uuid.uuid4().hex}{arquivo.suffix}"
        arquivo.rename(temporario)
        temporarios.append(temporario)

    for indice, arquivo in enumerate(sorted(temporarios), start=1):
        novo_nome = pasta / f"{indice}{arquivo.suffix.lower()}"
        arquivo.rename(novo_nome)
        print(f"{arquivo.name} -> {novo_nome.name}")

    print(f"\nRenomeação concluída: {len(temporarios)} arquivos processados.")


if __name__ == "__main__":
    renomear_arquivos()