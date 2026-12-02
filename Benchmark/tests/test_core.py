import csv
import tempfile
import unittest
from pathlib import Path

import sys

CURRENT = Path(__file__).resolve().parents[1]
if str(CURRENT) not in sys.path:
    sys.path.insert(0, str(CURRENT))

from core import (
    coletar_metadados_ambiente,
    medir,
    medir_modelos_individuais,
    medir_variantes,
    resumir,
    salvar_csv,
)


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

    def test_resumir_calcula_percentis_p50_p95_p99_e_fps(self):
        medicoes = [
            {"identificador": "algoritmo_x", "tempo_ms": float(v), "erro": ""}
            for v in (100, 20, 60, 40, 80, 10, 50, 30, 90, 70)
        ]
        medicoes.append({"identificador": "algoritmo_x", "tempo_ms": 9999.0, "erro": "RuntimeError: falha"})

        resumo = resumir(medicoes)
        self.assertEqual(len(resumo), 1)
        item = resumo[0]
        self.assertEqual(item["n"], 10)
        self.assertEqual(item["media_ms"], 55.0)
        self.assertEqual(item["min_ms"], 10.0)
        self.assertEqual(item["p50_ms"], 55.0)
        self.assertEqual(item["p95_ms"], 95.5)
        self.assertEqual(item["p99_ms"], 99.1)
        self.assertEqual(item["max_ms"], 100.0)
        self.assertEqual(item["fps"], 18.18)

    def test_resumir_amostra_unica_e_tempo_zero(self):
        resumo = resumir([
            {"identificador": "zero", "tempo_ms": 0.0, "erro": ""},
        ])
        self.assertEqual(len(resumo), 1)
        self.assertEqual(resumo[0]["desvio_padrao_ms"], 0.0)
        self.assertEqual(resumo[0]["p50_ms"], 0.0)
        self.assertEqual(resumo[0]["p95_ms"], 0.0)
        self.assertEqual(resumo[0]["p99_ms"], 0.0)
        self.assertEqual(resumo[0]["fps"], 0.0)

    def test_coletar_metadados_ambiente_neutro(self):
        meta = coletar_metadados_ambiente()
        for chave in (
            "data_hora_iso",
            "data",
            "hora",
            "sistema_operacional",
            "python_versao",
            "cpu_modelo",
            "cpu_nucleos_logicos",
            "gpu_disponivel",
            "gpu_nome",
            "hardware_resumo",
        ):
            self.assertIn(chave, meta)
        self.assertIsInstance(meta["gpu_disponivel"], bool)
        self.assertTrue(meta["hardware_resumo"])


if __name__ == "__main__":
    unittest.main()
