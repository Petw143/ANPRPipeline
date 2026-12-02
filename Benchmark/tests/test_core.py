import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_isolamento_camada_neutra_sem_dominio(self):
        padrao_dominio = re.compile(
            r"(?:import\s+pipeline|from\s+pipeline|Functions\.|Models/|mercosur|renavam|placa|piv)",
            re.IGNORECASE,
        )
        for nome in ("core.py", "telemetria.py", "benchmark.py", "adapter_exemplo.py"):
            conteudo = (CURRENT / nome).read_text(encoding="utf-8")
            correspondencia = padrao_dominio.search(conteudo)
            self.assertIsNone(
                correspondencia,
                f"Referência de domínio encontrada em {nome}: {correspondencia.group(0) if correspondencia else ''}",
            )

    def test_benchmark_cli_neutro_com_adaptador_e_telemetria(self):
        import benchmark

        with tempfile.TemporaryDirectory() as diretorio:
            raiz = Path(diretorio)
            imagem = raiz / "img.jpg"
            imagem.write_bytes(b"fake-image")
            peso = raiz / "modelo_a.bin"
            peso.write_bytes(b"0" * 1024 * 64)

            adaptador = raiz / "adaptador_tmp.py"
            adaptador.write_text(
                "\n".join([
                    "from pathlib import Path",
                    f"PESO = Path({str(peso)!r})",
                    "def criar_modelos_individuais(imagens):",
                    "    return {'modelo_a': lambda: len(imagens)}",
                    "def criar_variantes_sistema(imagens):",
                    "    return {'sistema_a': lambda: len(imagens)}",
                    "def obter_caminhos_modelos():",
                    "    return {'modelo_a': PESO}",
                ]),
                encoding="utf-8",
            )
            saida = raiz / "out"
            argv = [
                "benchmark.py",
                "--adapter",
                str(adaptador),
                "--images",
                str(imagem),
                "--pipeline",
                "--repetitions",
                "2",
                "--warmup",
                "1",
                "--telemetria",
                "off",
                "--output",
                str(saida),
            ]
            with patch.object(sys, "argv", argv):
                benchmark.main()

            resumo_json = json.loads((saida / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("metadata", resumo_json)
            self.assertIn("memoria", resumo_json)
            self.assertIn("antes", resumo_json["memoria"])
            self.assertIn("depois", resumo_json["memoria"])
            self.assertIn("telemetria_hardware", resumo_json)
            self.assertEqual(resumo_json["telemetria_hardware"]["backend"], "none")
            self.assertIn("modelo_a", resumo_json["tamanhos_modelos_mb"])
            self.assertGreater(resumo_json["tamanho_total_modelos_mb"], 0.0)
            self.assertEqual(len(resumo_json["results"]), 2)


if __name__ == "__main__":
    unittest.main()
