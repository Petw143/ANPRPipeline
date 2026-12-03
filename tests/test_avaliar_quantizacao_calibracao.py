import tempfile
import unittest
from pathlib import Path

from Benchmark.experimentos.avaliar_quantizacao_calibracao import (
    amostrar_imagens_deterministico,
    main,
    resolver_caminhos_variante,
    resumir_fidelidade_indomain,
)
from Benchmark.experimentos.comparar_yolo26_ocr import calcular_cer, extrair_placas_referencia
from main import comparar_placa_com_rotulo


class AvaliarQuantizacaoCalibracaoTests(unittest.TestCase):
    def test_amostrar_imagens_deterministico_respeita_seed_e_quantidade(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            for idx in range(10):
                (pasta / f"amostra_{idx:02d}.jpg").write_bytes(b"img")
            (pasta / "ignorar.txt").write_text("x", encoding="utf-8")

            s1 = amostrar_imagens_deterministico(pasta, quantidade=4, seed=42)
            s2 = amostrar_imagens_deterministico(pasta, quantidade=4, seed=42)
            self.assertEqual(len(s1), 4)
            self.assertEqual([p.name for p in s1], [p.name for p in s2])

    def test_resumir_fidelidade_indomain_calcula_acordos_e_cer_contra_fp32(self):
        refs = [
            {"placa": "ABC1234", "placa_bruta": "ABC1234", "valida": True, "confianca": 0.9},
            {"placa": "XYZ5678", "placa_bruta": "XYZ5678", "valida": True, "confianca": 0.8},
        ]
        preds = [
            {"placa": "ABC1234", "placa_bruta": "ABC1234", "valida": True, "confianca": 0.88},
            {"placa": "XYZ5670", "placa_bruta": "XYZ5670", "valida": True, "confianca": 0.70},
        ]
        resumo = resumir_fidelidade_indomain("int8_entropy_perchannel", "renavam", preds, refs)
        self.assertEqual(resumo["total_amostras"], 2)
        self.assertEqual(resumo["acordos_fp32"], 1)
        self.assertEqual(resumo["acordo_fp32_pct"], 50.0)
        self.assertEqual(resumo["leituras_validas_regex"], 2)
        self.assertEqual(resumo["cer_vs_fp32_medio"], round((0.0 + (1 / 7)) / 2, 4))

    def test_resolver_caminhos_variante_e_dry_run(self):
        caminhos = resolver_caminhos_variante("int8_entropy_perchannel")
        self.assertTrue(str(caminhos["mercosur"]).endswith("cx_01/entropy_perchannel/V26Medium/mercosur.onnx"))
        with self.assertRaises(ValueError):
            resolver_caminhos_variante("inexistente")

        main(["--dry-run", "--limite", "5"])

    def test_rotulo_multiplaca_nao_stringifica_lista_na_avaliacao(self):
        rotulo_121 = {"placa": ["FWA6B37", "FHH7F08"], "modelo": ["mercosul", "mercosul"]}
        self.assertEqual(extrair_placas_referencia(rotulo_121), ["FWA6B37", "FHH7F08"])
        self.assertTrue(comparar_placa_com_rotulo("FWA6B37", rotulo_121))
        self.assertTrue(comparar_placa_com_rotulo("FHH7F08", rotulo_121))
        self.assertEqual(calcular_cer("FYA6B37", rotulo_121), round(1 / 7, 4))


if __name__ == "__main__":
    unittest.main()
