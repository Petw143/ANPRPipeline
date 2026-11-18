import csv
import tempfile
import unittest
from pathlib import Path

import sys

CURRENT = Path(__file__).resolve().parents[1]
if str(CURRENT) not in sys.path:
    sys.path.insert(0, str(CURRENT))

from core import medir, medir_modelos_individuais, medir_variantes, resumir, salvar_csv


class CoreBenchmarkTests(unittest.TestCase):
    def test_medir_retorna_tempo_sem_erro(self):
        tempo, erro = medir(lambda: 1 + 1)
        self.assertGreaterEqual(tempo, 0)
        self.assertEqual(erro, "")

    def test_medir_captura_excecao(self):
        tempo, erro = medir(lambda: (_ for _ in ()).throw(RuntimeError("falha")))
        self.assertGreaterEqual(tempo, 0)
        self.assertIn("RuntimeError", erro)

    def test_medir_modelos_individuais_e_resumir(self):
        executaveis = {
            "modelo_a": lambda: None,
            "modelo_b": lambda: None,
        }
        medicoes = medir_modelos_individuais(
            executaveis,
            repeticoes=3,
            warmup=1,
            seed=42,
        )
        resumo = resumir(medicoes)

        self.assertEqual(len(medicoes), 6)
        self.assertEqual(len(resumo), 2)
        self.assertTrue(all(item["n"] == 3 for item in resumo))

    def test_medir_variantes_alternadas(self):
        medicoes = medir_variantes(
            {"variante_a": lambda: None, "variante_b": lambda: None},
            repeticoes=4,
            warmup=0,
            seed=42,
        )
        self.assertEqual(len(medicoes), 8)
        self.assertEqual({item["identificador"] for item in medicoes}, {"variante_a", "variante_b"})

    def test_salvar_csv_cria_arquivo(self):
        with tempfile.TemporaryDirectory() as diretorio:
            destino = Path(diretorio) / "resultado.csv"
            salvar_csv(
                destino,
                [{"identificador": "teste", "n": 1}],
                ["identificador", "n"],
            )
            with destino.open("r", newline="", encoding="utf-8") as arquivo:
                linhas = list(csv.DictReader(arquivo))

            self.assertEqual(linhas[0]["identificador"], "teste")


if __name__ == "__main__":
    unittest.main()
