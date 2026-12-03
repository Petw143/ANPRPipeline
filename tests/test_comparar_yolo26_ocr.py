import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Benchmark.experimentos.comparar_yolo26_ocr import (
    _montar_especificacoes_bracos,
    calcular_acuracia_posicional,
    calcular_cer,
    decodificar_ctc_logits,
    distancia_levenshtein,
    extrair_candidato_placa_ocr,
    extrair_placas_referencia,
    main,
    normalizar_texto_ocr,
    tabela_compatibilidade_exportacao,
)


class CompararYOLO26OCRTests(unittest.TestCase):
    def test_metricas_texto_levenshtein_cer_e_posicional(self):
        self.assertEqual(normalizar_texto_ocr("abc-1d23 "), "ABC1D23")
        self.assertEqual(distancia_levenshtein("ABC1D23", "ABC1D23"), 0)
        self.assertEqual(distancia_levenshtein("RIZOD33", "RIZ0D33"), 1)
        self.assertEqual(calcular_cer("RIZOD33", "RIZ0D33"), round(1 / 7, 4))
        self.assertEqual(calcular_cer("", "ABC1234"), 1.0)
        self.assertEqual(calcular_acuracia_posicional("RIZOD33", "RIZ0D33"), round(6 / 7, 4))

    def test_metricas_suportam_rotulo_multiplaca_sem_serializar_lista(self):
        rotulo_121 = {"placa": ["FWA6B37", "FHH7F08"], "modelo": ["mercosul", "mercosul"]}
        self.assertEqual(extrair_placas_referencia(rotulo_121), ["FWA6B37", "FHH7F08"])
        self.assertEqual(calcular_cer("FWA6B37", rotulo_121), 0.0)
        self.assertEqual(calcular_cer("FHH7F08", rotulo_121), 0.0)
        self.assertEqual(calcular_cer("FWA6G37", rotulo_121), round(1 / 7, 4))
        self.assertEqual(calcular_acuracia_posicional("FWA6B37", rotulo_121), 1.0)
        self.assertEqual(calcular_acuracia_posicional("FWA6G37", rotulo_121), round(6 / 7, 4))

    def test_extrair_candidato_filtra_ruidos_e_aplica_regex(self):
        registros = [
            {"text": "BRASIL", "confidence": 0.99, "detection_confidence": 0.90, "line": 0},
            {"text": "VERSA", "confidence": 0.99, "detection_confidence": 0.45, "line": 1},
            {"text": "RIZOD33", "confidence": 0.98, "detection_confidence": 0.84, "line": 2},
        ]
        cand = extrair_candidato_placa_ocr(registros)
        self.assertEqual(cand["placa_bruta"], "RIZOD33")
        self.assertEqual(cand["placa_corrigida"], "RIZ0D33")
        self.assertFalse(cand["valida_bruta"])
        self.assertTrue(cand["valida_corrigida"])
        self.assertTrue(cand["passou_somente_por_regex"])

    def test_extrair_candidato_concatena_palavras_na_mesma_linha_ou_duas_linhas(self):
        registros = [
            {"text": "ABC", "confidence": 0.95, "detection_confidence": 0.88, "line": 0},
            {"text": "1D23", "confidence": 0.96, "detection_confidence": 0.89, "line": 0},
        ]
        cand = extrair_candidato_placa_ocr(registros)
        self.assertEqual(cand["placa_bruta"], "ABC1D23")
        self.assertEqual(cand["placa_corrigida"], "ABC1D23")
        self.assertTrue(cand["valida_bruta"])
        self.assertFalse(cand["passou_somente_por_regex"])

        duas_linhas = [
            {"text": "BRA", "confidence": 0.91, "detection_confidence": 0.80, "line": 0},
            {"text": "2E19", "confidence": 0.92, "detection_confidence": 0.81, "line": 1},
        ]
        cand_moto = extrair_candidato_placa_ocr(duas_linhas)
        self.assertEqual(cand_moto["placa_corrigida"], "BRA2E19")
        self.assertTrue(cand_moto["valida_bruta"])

    def test_extrair_candidato_preserva_antigo_valido_sem_converter_para_mercosul(self):
        registros = [
            {"text": "KIA", "confidence": 0.88, "detection_confidence": 0.60, "line": 0},
            {"text": "HNK7624", "confidence": 0.97, "detection_confidence": 0.90, "line": 1},
        ]
        cand = extrair_candidato_placa_ocr(registros)
        self.assertEqual(cand["placa_bruta"], "HNK7624")
        self.assertEqual(cand["placa_corrigida"], "HNK7624")
        self.assertTrue(cand["valida_bruta"])
        self.assertTrue(cand["valida_corrigida"])
        self.assertFalse(cand["passou_somente_por_regex"])

    def test_extrair_candidato_lista_vazia(self):
        cand = extrair_candidato_placa_ocr([])
        self.assertEqual(cand["placa_bruta"], "")
        self.assertEqual(cand["placa_corrigida"], "")
        self.assertFalse(cand["valida_corrigida"])

    def test_decodificar_ctc_logits_remove_blank_e_repeticoes(self):
        caracteres = ["", "A", "B", "1", " "]
        # Sequência alvo de índices CTC: [1(A), 1(A), 0(blank), 1(A), 2(B), 3(1)] -> "AAB1"
        seq = [1, 1, 0, 1, 2, 3]
        probs = np.zeros((1, len(seq), len(caracteres)), dtype=np.float32)
        for t, idx in enumerate(seq):
            probs[0, t, idx] = 0.9
        leituras = decodificar_ctc_logits(probs, caracteres)
        self.assertEqual(len(leituras), 1)
        self.assertEqual(leituras[0][0], "AAB1")
        self.assertAlmostEqual(leituras[0][1], 0.9, places=5)

    def test_tabela_compatibilidade_exportacao_e_cli_dry_run(self):
        tabela = tabela_compatibilidade_exportacao()
        self.assertEqual(len(tabela), 2)
        with patch.object(
            sys,
            "argv",
            ["comparar_yolo26_ocr.py", "--dry-run", "--limite", "5"],
        ):
            main()

    def test_montar_especificacoes_bracos_com_pesos_ft_crop_e_full_separados(self):
        from argparse import Namespace

        args = Namespace(
            bracos=["baseline_m_n_m_m"],
            modelo_yolo26_ocr=Path("puro.pt"),
            modelo_yolo26_ocr_ft=None,
            modelo_yolo26_ocr_ft_crop=Path("ft_crop.pt"),
            modelo_yolo26_ocr_ft_full=Path("ft_full.pt"),
            todos_ft_disponiveis=False,
        )
        specs = _montar_especificacoes_bracos(args)
        por_nome = {s["braco"]: s for s in specs}
        self.assertEqual(set(por_nome), {"baseline_m_n_m_m", "yolo26_ocr_ft_full", "yolo26_ocr_ft_crop"})
        self.assertEqual(por_nome["yolo26_ocr_ft_crop"]["modelo_text"], Path("ft_crop.pt"))
        self.assertEqual(por_nome["yolo26_ocr_ft_full"]["modelo_text"], Path("ft_full.pt"))

        with patch.object(
            sys,
            "argv",
            [
                "comparar_yolo26_ocr.py",
                "--modelo-yolo26-ocr-ft-crop",
                "Models/YOLO26_OCR/yolo26_text_ft_best.pt",
                "--modelo-yolo26-ocr-ft-full",
                "Models/YOLO26_OCR/yolo26_text_ft_best_veiculo_placa_inteira.pt",
                "--dry-run",
                "--limite",
                "5",
            ],
        ):
            main()


if __name__ == "__main__":
    unittest.main()
