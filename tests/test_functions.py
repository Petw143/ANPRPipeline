"""Testes unitários para módulos puros de Functions/ (sem depender de Models/)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Functions.cache_modelos import (
    ModelosNaoEncontradosError,
    carregar_modelo_com_cache,
    limpar_cache,
    listar_modelos_em_cache,
)
from Functions.classificar_placa_por_cor import (
    calcular_percentual_azul,
    classificar_placa_por_cor,
)
from Functions.corrigir_perspectiva import ordenar_pontos
from Functions.crop_placa import crop_placa
from Functions.extrair_rotulos import _normalizar_modelo
from Functions.is_placa_dentro_do_carro import (
    calcular_score_compatibilidade,
    is_placa_dentro_do_carro,
)
from Functions.melhorar_qualidade_placa import (
    aplicar_melhorias_condicionais,
    upscale_e_melhorar_contraste,
)
from Functions.ordenar_deteccoes_por_x import (
    ordenar_caixas_ocr,
    ordenar_deteccoes_por_x,
)
from Functions.validar_placa_mercosul import (
    corrigir_placa,
    normalizar_padrao_placa,
    validar_placa,
)
from Functions.validar_placa_tolerancia import (
    analisar_erro_ocr,
    validar_com_tolerancia,
)


def _det(nome, x1, y1, x2, y2):
    return {"name": nome, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}


class ValidarPlacaTests(unittest.TestCase):
    def test_normalizar_padrao_placa(self):
        self.assertEqual(normalizar_padrao_placa("antigo"), "antigo")
        self.assertEqual(normalizar_padrao_placa("RENAVAM"), "antigo")
        self.assertEqual(normalizar_padrao_placa("mercosul"), "mercosul")
        self.assertEqual(normalizar_padrao_placa("PIV"), "mercosul")
        self.assertEqual(normalizar_padrao_placa("ambos"), "ambos")
        self.assertEqual(normalizar_padrao_placa(None), "")

    def test_validar_placa_mercosul_antigo_e_ambos(self):
        self.assertEqual(validar_placa("abc1d23", "mercosul"), "ABC1D23")
        self.assertFalse(validar_placa("ABC1234", "mercosul"))
        self.assertEqual(validar_placa("abc1234", "antigo"), "ABC1234")
        self.assertEqual(validar_placa("abc1234", "renavam"), "ABC1234")
        self.assertEqual(validar_placa("abc1d23", "ambos"), "ABC1D23")
        self.assertEqual(validar_placa("abc1234", "ambos"), "ABC1234")
        self.assertFalse(validar_placa("AB12", "ambos"))
        self.assertFalse(validar_placa("ABC1234", "invalido"))

    def test_corrigir_placa_confusoes_e_tamanhos(self):
        self.assertEqual(corrigir_placa("0X18882", "antigo"), "OXI8882")
        self.assertEqual(corrigir_placa("0X18882", "renavam"), "OXI8882")
        self.assertEqual(corrigir_placa("4B05678", "antigo"), "ABO5678")
        self.assertEqual(corrigir_placa("ab5123o", "mercosul"), "ABS1Z30")
        self.assertEqual(corrigir_placa("PHW7G07", "mercosul"), "PHW7G07")
        self.assertEqual(corrigir_placa("0X18882", "ambos"), "OXI8B82")
        self.assertEqual(corrigir_placa("0X18982", "ambos"), "OXI8982")
        self.assertFalse(corrigir_placa("ABC123", "mercosul"))
        self.assertFalse(corrigir_placa("1234567", "invalido"))


class ValidarToleranciaTests(unittest.TestCase):
    def test_validar_com_tolerancia(self):
        self.assertEqual(
            validar_com_tolerancia("ABC1234", padrao="renavam"),
            ("ABC1234", False, None),
        )
        self.assertEqual(
            validar_com_tolerancia("ABC1O34", padrao="renavam"),
            ("ABC1O34", True, "ABC1034"),
        )
        self.assertEqual(
            validar_com_tolerancia("ZZZ", padrao="mercosul"),
            ("ZZZ", False, None),
        )

    def test_analisar_erro_ocr(self):
        res_ok = analisar_erro_ocr("ABC1O34", "ABC1034")
        self.assertEqual(res_ok["total_erros"], 1)
        self.assertEqual(res_ok["erros"][0]["tipo"], "confusao_similar")

        res_tam = analisar_erro_ocr("ABC12", "ABC1234")
        self.assertEqual(res_tam["erros"][0]["tipo"], "tamanho_diferente")


class OrdenarDeteccoesTests(unittest.TestCase):
    def test_ordenar_uma_linha(self):
        deteccoes = [
            _det("3", 70, 10, 80, 40),
            _det("A", 10, 10, 20, 40),
            _det("2", 60, 10, 68, 40),
            _det("B", 22, 10, 32, 40),
            _det("C", 34, 10, 44, 40),
            _det("D", 50, 10, 58, 40),
            _det("1", 45, 10, 49, 40),
        ]
        self.assertEqual(ordenar_deteccoes_por_x(json.dumps(deteccoes)), "ABC1D23")

    def test_ordenar_duas_linhas_moto(self):
        deteccoes = [
            _det("4", 60, 60, 75, 95),
            _det("B", 30, 10, 45, 45),
            _det("1", 10, 60, 25, 95),
            _det("C", 50, 10, 65, 45),
            _det("3", 42, 60, 58, 95),
            _det("A", 10, 10, 25, 45),
            _det("2", 26, 60, 40, 95),
        ]
        self.assertEqual(ordenar_deteccoes_por_x(json.dumps(deteccoes)), "ABC1234")

    def test_ordenar_casos_borda(self):
        self.assertEqual(ordenar_deteccoes_por_x("[]"), "")
        self.assertEqual(ordenar_deteccoes_por_x("{json_invalido"), "")
        self.assertEqual(ordenar_deteccoes_por_x(json.dumps([_det("X", 0, 0, 10, 20)])), "X")

    def test_ordenar_caixas_ocr_equivalente_ao_json(self):
        class _FakeBoxes:
            def __init__(self, itens):
                self.xyxy = np.array(
                    [[d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"]] for d in itens],
                    dtype=np.float32,
                )
                nomes_unicos = sorted({d["name"] for d in itens})
                self._names = {i: n for i, n in enumerate(nomes_unicos)}
                inv = {n: i for i, n in self._names.items()}
                self.cls = np.array([inv[d["name"]] for d in itens], dtype=np.int64)

            def __len__(self):
                return len(self.xyxy)

        uma_linha = [
            _det("3", 70, 10, 80, 40),
            _det("A", 10, 10, 20, 40),
            _det("2", 60, 10, 68, 40),
            _det("B", 22, 10, 32, 40),
            _det("C", 34, 10, 44, 40),
            _det("D", 50, 10, 58, 40),
            _det("1", 45, 10, 49, 40),
        ]
        duas_linhas = [
            _det("4", 60, 60, 75, 95),
            _det("B", 30, 10, 45, 45),
            _det("1", 10, 60, 25, 95),
            _det("C", 50, 10, 65, 45),
            _det("3", 42, 60, 58, 95),
            _det("A", 10, 10, 25, 45),
            _det("2", 26, 60, 40, 95),
        ]
        for caso in (uma_linha, duas_linhas):
            fb = _FakeBoxes(caso)
            self.assertEqual(
                ordenar_caixas_ocr(fb, fb._names),
                ordenar_deteccoes_por_x(json.dumps(caso)),
            )

        self.assertEqual(ordenar_caixas_ocr(None, {}), "")
        self.assertEqual(ordenar_caixas_ocr(_FakeBoxes([]), {}), "")


class ValidacaoEspacialECropTests(unittest.TestCase):
    def test_is_placa_dentro_do_carro(self):
        carro = [100, 100, 500, 400]
        placa_interna = [250, 300, 350, 340]
        placa_externa = [600, 100, 700, 140]
        placa_borda = [485, 300, 515, 340]

        self.assertTrue(is_placa_dentro_do_carro(carro, placa_interna))
        self.assertFalse(is_placa_dentro_do_carro(carro, placa_externa))
        self.assertGreater(
            calcular_score_compatibilidade(carro, placa_borda, tolerancia_percentual=0.05),
            0.35,
        )
        self.assertEqual(calcular_score_compatibilidade(carro, [10, 10, 10, 20]), 0.0)

    def test_crop_placa_valido_e_invalido(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        crop = crop_placa(img, [20, 10, 120, 60])
        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape, (50, 100, 3))

        gray = np.zeros((100, 200), dtype=np.uint8)
        crop_gray = crop_placa(gray, [0, 0, 50, 25])
        self.assertEqual(crop_gray.shape, (25, 50))

        # Clamping seguro em bordas levemente extrapoladas
        crop_esq = crop_placa(img, [-5, 10, 50, 40])
        self.assertIsNotNone(crop_esq)
        self.assertEqual(crop_esq.shape, (30, 50, 3))

        crop_dir = crop_placa(img, [10, 10, 250, 40])
        self.assertIsNotNone(crop_dir)
        self.assertEqual(crop_dir.shape, (30, 190, 3))

        # Casos totalmente fora ou inválidos retornam None
        self.assertIsNone(crop_placa(img, [-50, 10, -5, 40]))
        self.assertIsNone(crop_placa(img, [220, 10, 260, 40]))
        self.assertIsNone(crop_placa(img, [50, 10, 20, 40]))
        self.assertIsNone(crop_placa(np.zeros((10,), dtype=np.uint8), [0, 0, 5, 1]))

    def test_ordenar_pontos_retangulo_e_losango_45_graus(self):
        ret = np.array([[300, 150], [100, 50], [100, 150], [300, 50]], dtype=np.float32)
        ord_ret = ordenar_pontos(ret)
        np.testing.assert_array_equal(
            ord_ret,
            np.array([[100, 50], [300, 50], [300, 150], [100, 150]], dtype=np.float32),
        )

        losango = np.array([[50, 100], [100, 50], [0, 50], [50, 0]], dtype=np.float32)
        ord_los = ordenar_pontos(losango)
        self.assertEqual(len({tuple(p) for p in ord_los}), 4)
        np.testing.assert_array_equal(
            ord_los,
            np.array([[50, 0], [100, 50], [50, 100], [0, 50]], dtype=np.float32),
        )


class ClassificacaoCorERotulosTests(unittest.TestCase):
    def test_classificar_placa_por_cor_mercosul_e_antigo(self):
        img_mercosul = np.full((100, 300, 3), 240, dtype=np.uint8)
        img_mercosul[0:25, :] = (161, 55, 14)  # Azul Mercosul em BGR
        tipo, conf, pct = classificar_placa_por_cor(img_mercosul)
        self.assertEqual(tipo, "mercosul")
        self.assertGreaterEqual(conf, 0.8)
        self.assertGreaterEqual(pct, 8.0)

        img_antigo = np.full((100, 300, 3), 200, dtype=np.uint8)
        tipo_a, conf_a, pct_a = classificar_placa_por_cor(img_antigo)
        self.assertEqual(tipo_a, "antigo")
        self.assertGreaterEqual(conf_a, 0.7)
        self.assertEqual(pct_a, 0.0)

        self.assertEqual(classificar_placa_por_cor(np.array([])), ("antigo", 0.0, 0.0))
        with self.assertRaises(ValueError):
            calcular_percentual_azul(img_antigo, regiao="invalida")

    def test_normalizar_modelo_extrair_rotulos(self):
        self.assertEqual(_normalizar_modelo("renavam"), "antigo")
        self.assertEqual(_normalizar_modelo("antigo"), "antigo")
        self.assertEqual(_normalizar_modelo("piv"), "mercosul")
        self.assertEqual(_normalizar_modelo(["mercosul", "renavam"]), ["mercosul", "antigo"])
        self.assertIsNone(_normalizar_modelo(None))


class MelhorarQualidadeTests(unittest.TestCase):
    def test_upscale_crop_150x50_controlado_e_bilateral_ativo(self):
        crop = np.full((50, 150, 3), 120, dtype=np.uint8)
        with patch("Functions.melhorar_qualidade_placa.cv2.bilateralFilter", wraps=cv2.bilateralFilter) as spy_bf:
            saida = upscale_e_melhorar_contraste(crop)
        self.assertEqual(saida.shape, (107, 320, 3))
        self.assertLess(saida.shape[1], 800)
        spy_bf.assert_called_once()

    def test_upscale_respeita_largura_maxima(self):
        crop_fino = np.full((20, 200, 3), 120, dtype=np.uint8)
        saida = upscale_e_melhorar_contraste(crop_fino)
        self.assertEqual(saida.shape, (64, 640, 3))

    def test_aplicar_melhorias_condicionais(self):
        crop_grande = np.full((80, 250, 3), 120, dtype=np.uint8)
        self.assertIs(aplicar_melhorias_condicionais(crop_grande, 0.90), crop_grande)

        crop_pequeno = np.full((50, 150, 3), 120, dtype=np.uint8)
        melhorada = aplicar_melhorias_condicionais(crop_pequeno, 0.95)
        self.assertEqual(melhorada.shape, (107, 320, 3))
        self.assertLess(melhorada.shape[1], 800)


class CacheModelosELazyLoadingTests(unittest.TestCase):
    def setUp(self):
        limpar_cache()

    def tearDown(self):
        limpar_cache()

    def test_cache_chave_abspath_e_task_e_diretorio_ncnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo_arq = Path(tmp) / "modelo.pt"
            modelo_arq.write_bytes(b"fake")
            modelo_dir = Path(tmp) / "modelo_ncnn_model"
            modelo_dir.mkdir()

            with patch("Functions.cache_modelos.YOLO", side_effect=lambda path, task="detect": f"{Path(path).name}:{task}") as mock_yolo:
                rel_path = Path(tmp) / "." / "modelo.pt"
                m1 = carregar_modelo_com_cache(str(modelo_arq), task="detect")
                m2 = carregar_modelo_com_cache(str(rel_path), task="detect")
                m3 = carregar_modelo_com_cache(str(modelo_arq), task="classify")
                m_dir = carregar_modelo_com_cache(str(modelo_dir), task="detect")

            self.assertEqual(m1, m2)
            self.assertNotEqual(m1, m3)
            self.assertEqual(m_dir, "modelo_ncnn_model:detect")
            self.assertEqual(mock_yolo.call_count, 3)
            self.assertEqual(len(listar_modelos_em_cache()), 3)

    def test_modelo_ausente_nao_trava_em_prompt(self):
        with patch("builtins.input", side_effect=AssertionError("Não deveria chamar input()")):
            with self.assertRaises(ModelosNaoEncontradosError):
                carregar_modelo_com_cache("/caminho/inexistente/peso.pt", permitir_prompt=False)

    def test_lazy_loading_carrega_apenas_modelo_ocr_necessario(self):
        import pipeline

        crop_fake = np.full((60, 200, 3), 150, dtype=np.uint8)
        for tipo_esperado, modelo_esperado, modelo_ignorado in [
            ("mercosul", "mercosur.pt", "renavam.pt"),
            ("antigo", "renavam.pt", "mercosur.pt"),
        ]:
            carregados = []

            def fake_loader(path, task="detect"):
                carregados.append((Path(path).name, task))
                return MagicMock()

            with patch("pipeline.cv2.imread", return_value=np.zeros((200, 200, 3), dtype=np.uint8)), \
                 patch("pipeline.carregar_modelo_com_cache", side_effect=fake_loader), \
                 patch("pipeline.detectar_e_validar_placa", return_value=(crop_fake, np.array([0, 0, 200, 60]), np.array([0, 0, 200, 200]), 0.9)), \
                 patch("pipeline.corrigir_perspectiva_placa", return_value=crop_fake), \
                 patch("pipeline.aplicar_melhorias_condicionais", return_value=crop_fake), \
                 patch("pipeline.classificar_tipo_placa", return_value=(tipo_esperado, 0.99)), \
                 patch("pipeline.detectar_e_ler_caracteres", return_value=("ABC1D23", True, 0.99, "ABC1D23")):
                pipeline.processar_placa("fake.jpg", salvar_resultados_yolo=False)

            nomes_carregados = [nome for nome, _ in carregados]
            self.assertIn(modelo_esperado, nomes_carregados)
            self.assertNotIn(modelo_ignorado, nomes_carregados)

    def test_modo_embarcado_desliga_todo_io_de_disco(self):
        import pipeline

        crop_fake = np.full((60, 200, 3), 150, dtype=np.uint8)
        flags_det = {}

        def fake_det_validar(img, mod, indice_saida=None, salvar_resultados=True):
            flags_det["det_salvar"] = salvar_resultados
            return (crop_fake, np.array([0, 0, 200, 60]), np.array([0, 0, 200, 200]), 0.9)

        def fake_ocr(img, tipo, piv, renavam, salvar_resultados=True):
            flags_det["ocr_salvar"] = salvar_resultados
            return ("ABC1D23", True, 0.99, "ABC1D23")

        with patch("pipeline.cv2.imread", return_value=np.zeros((200, 200, 3), dtype=np.uint8)), \
             patch("pipeline.cv2.imwrite", side_effect=AssertionError("Não deveria gravar arquivos")), \
             patch("pipeline.carregar_modelo_com_cache", return_value=MagicMock()), \
             patch("pipeline.detectar_e_validar_placa", side_effect=fake_det_validar), \
             patch("pipeline.corrigir_perspectiva_placa", return_value=crop_fake), \
             patch("pipeline.aplicar_melhorias_condicionais", return_value=crop_fake), \
             patch("pipeline.classificar_tipo_placa", return_value=("mercosul", 0.99)), \
             patch("pipeline.detectar_e_ler_caracteres", side_effect=fake_ocr):
            res = pipeline.processar_placa(
                "fake.jpg",
                salvar_crop=True,
                debug_preprocessamento=True,
                salvar_resultados_yolo=True,
                modo_embarcado=True,
            )

        self.assertFalse(flags_det["det_salvar"])
        self.assertFalse(flags_det["ocr_salvar"])
        self.assertIsNone(res["crop_salvo"])
        self.assertIsNone(res["debug_preprocessado"])
        self.assertIsNone(res["debug_crop"])


if __name__ == "__main__":
    unittest.main()
