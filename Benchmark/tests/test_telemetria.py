import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CURRENT = Path(__file__).resolve().parents[1]
if str(CURRENT) not in sys.path:
    sys.path.insert(0, str(CURRENT))

from telemetria import (
    ColetorTelemetriaHardware,
    calcular_tamanho_em_disco_mb,
    ler_temperatura_thermal_sysfs,
    medir_memoria_processo,
    parsear_linha_tegrastats,
    parsear_saida_vcgencmd_temp,
    parsear_throttled_vcgencmd,
)


class TelemetriaBenchmarkTests(unittest.TestCase):
    def test_parsear_linha_tegrastats_jetson_orin(self):
        linha = (
            "12-01-2026 23:40:00 RAM 3412/7620MB (lfb 512x4MB) CPU [18%@1510,20%@1510] "
            "GR3D_FREQ 48% CPU@54.2C GPU@51.8C tj@54.5C VDD_IN 7420mW/7150mW"
        )
        dados = parsear_linha_tegrastats(linha)
        self.assertEqual(dados["temp_c"], 54.5)
        self.assertEqual(dados["potencia_w"], 7.42)
        self.assertEqual(dados["ram_usada_mb"], 3412)
        self.assertEqual(dados["gpu_uso_pct"], 48)

    def test_parsear_vcgencmd_temp_e_throttled(self):
        self.assertEqual(parsear_saida_vcgencmd_temp("temp=58.4'C\n"), 58.4)
        self.assertIsNone(parsear_saida_vcgencmd_temp("erro"))
        self.assertFalse(parsear_throttled_vcgencmd("throttled=0x0\n"))
        self.assertTrue(parsear_throttled_vcgencmd("throttled=0x50000\n"))

    def test_ler_temperatura_thermal_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            z0 = base / "thermal_zone0"
            z1 = base / "thermal_zone1"
            z0.mkdir()
            z1.mkdir()
            (z0 / "temp").write_text("48500\n", encoding="utf-8")
            (z1 / "temp").write_text("52200\n", encoding="utf-8")
            self.assertEqual(ler_temperatura_thermal_sysfs(base), 52.2)

    def test_calcular_tamanho_em_disco_mb_arquivo_e_diretorio_ncnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            arq = base / "modelo.onnx"
            arq.write_bytes(b"a" * (1024 * 1024))
            ncnn_dir = base / "modelo_ncnn_model"
            ncnn_dir.mkdir()
            (ncnn_dir / "model.ncnn.bin").write_bytes(b"b" * (512 * 1024))
            (ncnn_dir / "model.ncnn.param").write_bytes(b"c" * (512 * 1024))

            self.assertEqual(calcular_tamanho_em_disco_mb([arq, arq, ncnn_dir]), 2.0)

    def test_coletor_telemetria_off_e_sysfs_mockado(self):
        with ColetorTelemetriaHardware(backend="off") as col_off:
            pass
        res_off = col_off.parar()
        self.assertEqual(res_off["backend"], "none")
        self.assertFalse(res_off["ativo"])

        with patch("telemetria.ler_temperatura_thermal_sysfs", return_value=49.0):
            col = ColetorTelemetriaHardware(backend="thermal_sysfs", intervalo_s=0.1)
            col.iniciar()
            res = col.parar()
        self.assertEqual(res["backend"], "thermal_sysfs")
        self.assertTrue(res["ativo"])
        self.assertGreaterEqual(res["amostras"], 1)
        self.assertEqual(res["temp_max_c"], 49.0)

        mem = medir_memoria_processo()
        self.assertGreater(mem["ram_rss_mb"], 0.0)


if __name__ == "__main__":
    unittest.main()
