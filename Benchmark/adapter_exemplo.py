"""
Exemplo mínimo de adaptador para reutilizar o benchmark em outro projeto.

Implemente estas funções no seu projeto e forneça o caminho deste arquivo ao:
python Benchmark/benchmark.py --adapter caminho_do_adaptador.py
"""

from ultralytics import YOLO


# Configure aqui os modelos e entradas do seu projeto.
MODELOS = {
    "modelo_a": "caminho/modelo_a.pt",
    "modelo_b": "caminho/modelo_b.pt",
}


def criar_modelos_individuais(caminhos_imagens):
    """Retorna identificadores associados a funções sem argumentos."""
    entradas = list(caminhos_imagens)
    indice = [0]
    executaveis = {}

    for identificador, caminho_modelo in MODELOS.items():
        modelo = YOLO(caminho_modelo, task="detect")

        def executar(modelo=modelo, indice=indice):
            caminho = entradas[indice[0] % len(entradas)]
            indice[0] += 1
            return modelo(str(caminho), verbose=False, save=False)

        executaveis[identificador] = executar

    return executaveis


def criar_variantes_sistema(caminhos_imagens):
    """Opcional: retorna variantes completas do pipeline."""
    entradas = list(caminhos_imagens)

    def variante_a():
        # Substitua pelo pipeline ou combinação de modelos do seu projeto.
        return {"variante": "a", "entrada": str(entradas[0])}

    def variante_b():
        # Substitua por uma segunda configuração ou alternativa comparável.
        return {"variante": "b", "entrada": str(entradas[0])}

    return {
        "variante_a": variante_a,
        "variante_b": variante_b,
    }
