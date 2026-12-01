import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preparar_calibracao_ptq import (
    amostrar_classificacao_balanceada,
    amostrar_imagens_deterministico,
    main as cli_main,
    preparar_calibracao_classify,
    preparar_calibracao_detect,
    validar_sem_data_leakage,
)


class PrepararCalibracaoPTQTests(unittest.TestCase):
    def test_bloqueio_data_leakage_dataset_test(self):
        caminho_test = PROJECT_ROOT / "Dataset" / "Test"
        with self.assertRaises(ValueError):
            validar_sem_data_leakage(caminho_test, permitir_teste_debug=False)

        resolvido = validar_sem_data_leakage(caminho_test, permitir_teste_debug=True)
        self.assertEqual(resolvido, caminho_test.resolve())

    def test_amostragem_deterministica_e_balanceamento_classificacao(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            imagens = [base / f"img_{i:02d}.jpg" for i in range(12)]
            for img in imagens:
                img.write_bytes(b"fake")

            amostra_a = amostrar_imagens_deterministico(imagens, quantidade=5, seed=42)
            amostra_b = amostrar_imagens_deterministico(imagens, quantidade=5, seed=42)
            self.assertEqual(len(amostra_a), 5)
            self.assertEqual(amostra_a, amostra_b)

            cls_train = base / "cls_train"
            (cls_train / "antigo").mkdir(parents=True)
            (cls_train / "mercosul").mkdir(parents=True)
            for i in range(8):
                (cls_train / "antigo" / f"a_{i}.jpg").write_bytes(b"a")
            for i in range(8):
                (cls_train / "mercosul" / f"m_{i}.jpg").write_bytes(b"m")

            bal = amostrar_classificacao_balanceada(cls_train, quantidade=10, seed=42)
            self.assertEqual(len(bal["antigo"]), 5)
            self.assertEqual(len(bal["mercosul"]), 5)

            # Se uma classe tiver menos amostras que a cota, redistribui na outra
            cls_desb = base / "cls_desb"
            (cls_desb / "antigo").mkdir(parents=True)
            (cls_desb / "mercosul").mkdir(parents=True)
            for i in range(2):
                (cls_desb / "antigo" / f"a_{i}.jpg").write_bytes(b"a")
            for i in range(10):
                (cls_desb / "mercosul" / f"m_{i}.jpg").write_bytes(b"m")

            bal2 = amostrar_classificacao_balanceada(cls_desb, quantidade=8, seed=42)
            self.assertEqual(len(bal2["antigo"]), 2)
            self.assertEqual(len(bal2["mercosul"]), 6)

    def test_preparar_calibracao_detect_gera_yaml_e_lista(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            origem = base / "raw_mercosur"
            (origem / "train" / "images").mkdir(parents=True)
            (origem / "train" / "labels").mkdir(parents=True)
            (origem / "data.yaml").write_text(
                yaml.safe_dump({"names": ["0", "1", "A"]}), encoding="utf-8"
            )
            for i in range(6):
                (origem / "train" / "images" / f"placa_{i}.jpg").write_bytes(b"jpg")
                (origem / "train" / "labels" / f"placa_{i}.txt").write_text(
                    "0 0.5 0.5 0.1 0.2\n", encoding="utf-8"
                )

            saida = base / "calibracao"
            res = preparar_calibracao_detect(
                familia="mercosur",
                diretorio_origem=origem,
                diretorio_saida=saida,
                quantidade=4,
                seed=42,
            )

            self.assertEqual(res["total_disponivel_train"], 6)
            self.assertEqual(res["amostradas"], 4)
            self.assertEqual(res["labels_copiados"], 4)
            yaml_lido = yaml.safe_load(Path(res["yaml"]).read_text(encoding="utf-8"))
            self.assertEqual(yaml_lido["train"], "images/train")
            self.assertEqual(yaml_lido["names"], {0: "0", 1: "1", 2: "A"})
            linhas_lista = Path(res["lista_imagens"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(linhas_lista), 4)

    def test_preparar_calibracao_classify_gera_train_val_balanceado(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            origem = base / "raw_cls"
            (origem / "train" / "antigo").mkdir(parents=True)
            (origem / "train" / "mercosul").mkdir(parents=True)
            for i in range(5):
                (origem / "train" / "antigo" / f"ant_{i}.jpg").write_bytes(b"a")
                (origem / "train" / "mercosul" / f"mer_{i}.jpg").write_bytes(b"m")

            saida = base / "calibracao"
            res = preparar_calibracao_classify(
                diretorio_origem=origem,
                diretorio_saida=saida,
                quantidade=6,
                seed=42,
            )

            self.assertEqual(res["por_classe"], {"antigo": 3, "mercosul": 3})
            self.assertEqual(len(list((saida / "classification" / "train" / "antigo").iterdir())), 3)
            self.assertEqual(len(list((saida / "classification" / "val" / "mercosul").iterdir())), 3)
            yaml_lido = yaml.safe_load(Path(res["yaml"]).read_text(encoding="utf-8"))
            self.assertEqual(yaml_lido["classes"], ["antigo", "mercosul"])

    def test_cli_dry_run_retorna_zero(self):
        self.assertEqual(cli_main(["--dry-run", "--quantidade", "300"]), 0)


if __name__ == "__main__":
    unittest.main()
