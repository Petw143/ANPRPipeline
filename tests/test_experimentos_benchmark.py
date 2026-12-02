import csv
import json
import tempfile
import unittest
from pathlib import Path

from Benchmark.experimentos import avaliar_resolucoes, metadados_experimento


class ExperimentosBenchmarkTests(unittest.TestCase):
    def test_montar_metadados_e_anexar_colunas_csv(self):
        meta = metadados_experimento.montar_metadados_experimento(
            experimento_id="exp_teste",
            script_origem="Benchmark/experimentos/teste.py",
            objetivo="Validar exportação científica",
            justificativa="Rastreabilidade em artigo",
            metodologia="Execução controlada",
            duracao_execucao_s=12.345,
            parametros={"batch": 1},
            data_hora_sobrescrita="2026-12-01 22:00:00",
        )
        self.assertEqual(meta["experimento_id"], "exp_teste")
        self.assertEqual(meta["execucao"]["duracao_execucao_s"], 12.35)
        self.assertEqual(meta["execucao"]["data"], "2026-12-01")
        self.assertEqual(meta["execucao"]["hora"], "22:00:00")
        self.assertIn("cpu_modelo", meta["ambiente"])
        self.assertIn("gpu_nome", meta["ambiente"])

        linhas = metadados_experimento.anexar_colunas_metadados_csv([{"x": 42}], meta)
        self.assertEqual(linhas[0]["x"], 42)
        self.assertEqual(linhas[0]["data_hora"], "2026-12-01 22:00:00")
        self.assertEqual(linhas[0]["duracao_benchmark_s"], 12.35)
        self.assertTrue(linhas[0]["gpu_nome"])

    def test_salvar_resultados_resolucoes_e_cli_converter_json(self):
        dados_fake = {
            "data": "2026-12-01 22:46:24",
            "duracao_estudo_s": 100.5,
            "parametros": {"formato": "pt", "device": "cpu"},
            "geometria_crops_det640": {
                "placas_detectadas_det640": 170,
                "submetidas_upscale_melhorias": 133,
                "submetidas_upscale_pct": 78.2,
                "crop_proc_largura_px": {"min": 202, "p25": 320, "mediana": 320, "media": 307.8, "p75": 320, "p95": 324, "max": 365},
            },
            "sweep_classificacao": [
                {
                    "imgsz": 224,
                    "cls_ok": 167,
                    "cls_total": 170,
                    "cls_pct": 98.2,
                    "erros_mercosul_para_antigo": 3,
                    "erros_antigo_para_mercosul": 0,
                    "conf_media": 0.9831,
                    "latencia_ms": {"media": 10.24, "mediana": 10.25, "p95": 10.98},
                    "speedup_etapa": 1.41,
                    "flops_relativos": 0.49,
                }
            ],
            "sweep_ocr": [
                {
                    "imgsz": 416,
                    "ocr_ok": 94,
                    "ocr_pct_172": 54.7,
                    "mercosul_ok": 62,
                    "mercosul_pct": 87.3,
                    "antigo_ok": 32,
                    "antigo_pct": 32.0,
                    "validas_regex": 104,
                    "regex_pct": 61.2,
                    "conf_media": 0.9014,
                    "latencia_ms": {"media": 128.4, "mediana": 114.7, "p95": 203.0},
                    "speedup_etapa": 1.76,
                    "flops_relativos": 0.423,
                }
            ],
            "sweep_deteccao": [
                {
                    "imgsz": 416,
                    "det_ok": 169,
                    "det_pct": 98.3,
                    "erros_det": 3,
                    "fora_carro": 0,
                    "cls_ok": 166,
                    "cls_total": 169,
                    "cls_pct": 98.2,
                    "ocr_ok": 105,
                    "ocr_pct": 61.0,
                    "mercosul_ok": 60,
                    "mercosul_pct": 84.5,
                    "antigo_ok": 45,
                    "antigo_pct": 45.0,
                    "latencia_etapa_det_ms": {"media": 195.1, "p95": 228.3},
                    "latencia_ms": {"media": 475.1, "mediana": 452.3, "p95": 646.0},
                    "fps": 2.1,
                    "speedup_etapa_det": 2.37,
                    "speedup_e2e": 1.32,
                    "flops_relativos": 0.423,
                }
            ],
            "combinacoes_e2e": [
                {
                    "perfil": "combo_512_224_416",
                    "config": {"det": 512, "cls": 224, "ocr": 416},
                    "det_ok": 169,
                    "det_pct": 98.3,
                    "cls_ok": 166,
                    "cls_total": 169,
                    "cls_pct": 98.2,
                    "validas_regex": 106,
                    "regex_pct": 62.7,
                    "ocr_ok": 96,
                    "ocr_pct": 55.8,
                    "mercosul_ok": 60,
                    "mercosul_pct": 84.5,
                    "antigo_ok": 36,
                    "antigo_pct": 36.0,
                    "tempo_total_s": 72.49,
                    "latencia_ms": {"media": 421.45, "mediana": 414.38, "p95": 487.82},
                    "fps": 2.37,
                    "speedup_e2e": 1.49,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            json_in = Path(tmp) / "c401_raw.json"
            out_dir = Path(tmp) / "saida"
            json_in.write_text(json.dumps(dados_fake), encoding="utf-8")

            codigo = avaliar_resolucoes.main(["--converter-json", str(json_in), "--output-dir", str(out_dir)])
            self.assertEqual(codigo, 0)

            for arq in (
                "geometria_crops.csv",
                "sweep_classificacao.csv",
                "sweep_ocr.csv",
                "sweep_deteccao.csv",
                "combinacoes_e2e.csv",
                "metadados.json",
            ):
                self.assertTrue((out_dir / arq).is_file(), arq)

            with (out_dir / "sweep_classificacao.csv").open("r", encoding="utf-8") as fp:
                linhas = list(csv.DictReader(fp))
            self.assertEqual(linhas[0]["imgsz"], "224")
            self.assertEqual(linhas[0]["data_hora"], "2026-12-01 22:46:24")
            self.assertEqual(linhas[0]["duracao_benchmark_s"], "100.5")

        self.assertEqual(avaliar_resolucoes.main(["--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
