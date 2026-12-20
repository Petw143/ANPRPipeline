import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Benchmark import benchmark_placas


class BenchmarkPlacasTests(unittest.TestCase):
    def test_resolver_especificacao_preset_e_caminhos_multiformato(self):
        self.assertEqual(
            benchmark_placas.resolver_especificacao_preset("M"),
            {"detection": "M", "classifier": "M", "mercosur": "M", "renavam": "M"},
        )
        self.assertEqual(
            benchmark_placas.resolver_especificacao_preset("m-n-s-n"),
            {"detection": "M", "classifier": "N", "mercosur": "S", "renavam": "N"},
        )
        for invalido in ("Z", "M-N-M", "M-N-Z-M", ""):
            with self.subTest(invalido=invalido):
                with self.assertRaises(ValueError):
                    benchmark_placas.resolver_especificacao_preset(invalido)

        caminhos_onnx = benchmark_placas.caminhos_do_preset(
            "M-N-M-M",
            models_dir="Models/Exportados/onnx_int8_seletivo",
            formato="onnx",
        )
        self.assertEqual(
            caminhos_onnx["detection"],
            Path("Models/Exportados/onnx_int8_seletivo/V26Medium/detection.onnx"),
        )
        self.assertEqual(
            caminhos_onnx["classifier"],
            Path("Models/Exportados/onnx_int8_seletivo/V26Nano/classification.onnx"),
        )

        caminhos_ncnn = benchmark_placas.caminhos_do_preset("N-N-S-S", models_dir="Models/V26", formato="ncnn")
        self.assertEqual(
            caminhos_ncnn["mercosur"],
            Path("Models/V26/V26Small/mercosur_ncnn_model"),
        )

    def test_kwargs_inferencia_individual_preserva_semantica_ocr(self):
        kw_det = benchmark_placas._montar_kwargs_inferencia_individual("detection", device="0", imgsz_deteccao=512)
        self.assertEqual(kw_det, {"verbose": False, "save": False, "imgsz": 512, "device": "0"})

        kw_cls = benchmark_placas._montar_kwargs_inferencia_individual("classifier", device="cpu")
        self.assertEqual(kw_cls, {"verbose": False, "save": False, "device": "cpu"})

        kw_mer = benchmark_placas._montar_kwargs_inferencia_individual("mercosur", device="0", imgsz_ocr=416)
        self.assertIsNone(kw_mer["nms"])
        self.assertNotIn("end2end", kw_mer)
        self.assertEqual(kw_mer["iou"], 0.25)
        self.assertEqual(kw_mer["imgsz"], 416)
        self.assertEqual(kw_mer["device"], "0")

        kw_ren = benchmark_placas._montar_kwargs_inferencia_individual("renavam")
        self.assertIsNone(kw_ren["nms"])
        self.assertNotIn("end2end", kw_ren)
        self.assertEqual(kw_ren["iou"], 0.25)
        self.assertNotIn("imgsz", kw_ren)

    def test_resumir_calcula_percentis_fps_e_tamanho_mb(self):
        resultados = [
            {"tipo": "modelo", "familia": "detection", "tamanho": "M", "modelo": "detection_M", "tempo_ms": float(v), "erro": ""}
            for v in (10, 20, 30, 40, 50)
        ]
        resultados.append({"tipo": "modelo", "familia": "detection", "tamanho": "M", "modelo": "detection_M", "tempo_ms": 999.0, "erro": "falha"})

        resumo = benchmark_placas.resumir(resultados, tamanhos_mb_mapa={"detection_M": 23.85})
        self.assertEqual(len(resumo), 1)
        item = resumo[0]
        self.assertEqual(item["n"], 5)
        self.assertEqual(item["media_ms"], 30.0)
        self.assertEqual(item["p50_ms"], 30.0)
        self.assertEqual(item["p95_ms"], 48.0)
        self.assertEqual(item["p99_ms"], 49.6)
        self.assertEqual(item["fps"], 33.33)
        self.assertEqual(item["tamanho_mb"], 23.85)

    def test_filtrar_presets_disponiveis_suporta_diretorio_ncnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            for fam, tam in (("detection", "V26Medium"), ("classification", "V26Nano"), ("mercosur", "V26Medium"), ("renavam", "V26Medium")):
                pasta = raiz / tam / f"{fam}_ncnn_model"
                pasta.mkdir(parents=True)
                (pasta / "model.ncnn.bin").write_bytes(b"x")

            disponiveis = benchmark_placas.filtrar_presets_disponiveis(
                ["S", "M-N-M-M"],
                models_dir=raiz,
                formato="ncnn",
            )
            self.assertEqual(disponiveis, ["M-N-M-M"])

    def test_cli_help_retorna_zero(self):
        with self.assertRaises(SystemExit) as ctx:
            benchmark_placas.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
