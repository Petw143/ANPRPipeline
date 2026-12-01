"""
Script CLI isolado do pipeline para preparar conjuntos de calibração INT8 (PTQ)
por etapa (`detection`, `classification`, `mercosur`, `renavam`) usando os splits
`train/` do Roboflow — mantendo `Dataset/Test/` estritamente intocado para
evitar data leakage.

Inclui também experimento comparativo controlado (20 imagens) entre crops crus
(`variante_a_cru`) e crops submetidos ao pré-processamento completo do pipeline
(`variante_b_pipeline`: `crop_placa` + `corrigir_perspectiva` +
`aplicar_melhorias_condicionais`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Any, Iterable, Sequence
import zipfile

from dotenv import find_dotenv, load_dotenv
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


FAMILIAS = ("detection", "classification", "mercosur", "renavam")
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASETS_ROBOFLOW: dict[str, dict[str, Any]] = {
    "detection": {
        "workspace": "tcc-vus7q",
        "project": "plate-detection04-plhos",
        "version": 3,
        "formato": "yolo26",
        "formatos_fallback": ("yolov8", "yolov11"),
        "tipo": "detect",
    },
    "classification": {
        "workspace": "tcc-vus7q",
        "project": "renavam-piv-classification-gkrs6",
        "version": 4,
        "formato": "folder",
        "formatos_fallback": (),
        "tipo": "classify",
    },
    "mercosur": {
        "workspace": "tcc-vus7q",
        "project": "mercosul_new",
        "version": 1,
        "formato": "yolo26",
        "formatos_fallback": ("yolov8", "yolov11"),
        "tipo": "detect",
    },
    "renavam": {
        "workspace": "tcc-vus7q",
        "project": "renavam_chars",
        "version": 3,
        "formato": "yolo26",
        "formatos_fallback": ("yolov8", "yolov11"),
        "tipo": "detect",
    },
}


def validar_sem_data_leakage(
    caminho_origem: str | Path,
    permitir_teste_debug: bool = False,
) -> Path:
    """
    Impede o uso acidental de `Dataset/Test/` na calibração PTQ, evitando data leakage.
    """
    resolvido = Path(caminho_origem).resolve()
    pasta_teste_oficial = (PROJECT_ROOT / "Dataset" / "Test").resolve()

    eh_teste = resolvido == pasta_teste_oficial or pasta_teste_oficial in resolvido.parents
    if eh_teste and not permitir_teste_debug:
        raise ValueError(
            f"BLOQUEADO (anti-data leakage): '{caminho_origem}' aponta para "
            f"'{pasta_teste_oficial}', reservado às 172 imagens de avaliação final. "
            "Use o split train/ dos datasets ou passe --permitir-teste-debug."
        )
    return resolvido


def listar_imagens(diretorio: str | Path) -> list[Path]:
    """
    Lista arquivos de imagem de um diretório ordenados de forma determinística.
    """
    base = Path(diretorio)
    if not base.exists():
        return []
    return sorted(
        (
            item
            for item in base.iterdir()
            if item.is_file() and item.suffix.lower() in EXTENSOES_IMAGEM
        ),
        key=lambda p: p.name.lower(),
    )


def amostrar_imagens_deterministico(
    imagens: Sequence[Path],
    quantidade: int,
    seed: int = 42,
) -> list[Path]:
    """
    Seleciona até `quantidade` imagens de forma determinística usando `seed`.
    """
    if isinstance(quantidade, bool) or not isinstance(quantidade, int) or quantidade <= 0:
        raise ValueError(f"quantidade inválida: {quantidade}. Informe inteiro > 0.")

    ordenadas = sorted((Path(p) for p in imagens), key=lambda p: str(p))
    if not ordenadas:
        return []

    qtd_efetiva = min(len(ordenadas), quantidade)
    rng = random.Random(seed)
    indices = list(range(len(ordenadas)))
    rng.shuffle(indices)
    selecionadas = [ordenadas[i] for i in indices[:qtd_efetiva]]
    return sorted(selecionadas, key=lambda p: p.name.lower())


def amostrar_classificacao_balanceada(
    diretorio_train: str | Path,
    quantidade: int,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """
    Amostra imagens de classificação dividindo igualmente entre as classes (ex.: 50%/50%),
    redistribuindo sobras se alguma classe possuir menos amostras que a cota.
    """
    if isinstance(quantidade, bool) or not isinstance(quantidade, int) or quantidade <= 0:
        raise ValueError(f"quantidade inválida: {quantidade}. Informe inteiro > 0.")

    base = Path(diretorio_train)
    if not base.is_dir():
        raise FileNotFoundError(f"Diretório de treino não encontrado: {base}")

    subpastas = sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name.lower())
    if not subpastas:
        raise ValueError(f"Nenhuma subpasta de classe encontrada em '{base}'.")

    pool_por_classe: dict[str, list[Path]] = {}
    for idx, subpasta in enumerate(subpastas):
        imgs = sorted((Path(p) for p in listar_imagens(subpasta)), key=lambda p: p.name.lower())
        rng = random.Random(seed + idx)
        imgs_embaralhadas = list(imgs)
        rng.shuffle(imgs_embaralhadas)
        pool_por_classe[subpasta.name] = imgs_embaralhadas

    cotas = {nome: 0 for nome in pool_por_classe}
    restante = min(quantidade, sum(len(v) for v in pool_por_classe.values()))

    classes_ativas = list(pool_por_classe.keys())
    while restante > 0 and classes_ativas:
        cota_rodada = max(1, restante // len(classes_ativas))
        progrediu = False
        novas_ativas = []
        for nome in classes_ativas:
            if restante <= 0:
                novas_ativas.append(nome)
                continue
            disponivel = len(pool_por_classe[nome]) - cotas[nome]
            adicionar = min(disponivel, cota_rodada, restante)
            if adicionar > 0:
                cotas[nome] += adicionar
                restante -= adicionar
                progrediu = True
            if cotas[nome] < len(pool_por_classe[nome]):
                novas_ativas.append(nome)
        if not progrediu:
            break
        classes_ativas = novas_ativas

    return {
        nome: sorted(pool_por_classe[nome][: cotas[nome]], key=lambda p: p.name.lower())
        for nome in pool_por_classe
    }


def carregar_api_key_roboflow() -> str:
    """
    Carrega `ROBOFLOW_API_KEY` do `.env` / ambiente sem hardcodar credenciais.
    """
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path)
    chave = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not chave:
        raise RuntimeError(
            "ROBOFLOW_API_KEY não encontrada no ambiente nem no arquivo .env. "
            "Configure ROBOFLOW_API_KEY antes de usar --baixar-roboflow."
        )
    return chave


def _limpar_e_recriar_diretorio(caminho: Path) -> Path:
    if caminho.exists():
        shutil.rmtree(caminho)
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def _dataset_raw_pronto(pasta_raw: Path, tipo: str) -> bool:
    if not pasta_raw.exists():
        return False
    if tipo == "classify":
        train_dir = pasta_raw / "train"
        if not train_dir.is_dir():
            return False
        return any(listar_imagens(sub) for sub in train_dir.iterdir() if sub.is_dir())
    img_dir = pasta_raw / "train" / "images"
    return img_dir.is_dir() and bool(listar_imagens(img_dir))


def baixar_dataset_roboflow(
    familia: str,
    destino_raw: str | Path,
    api_key: str,
    forcar_download: bool = False,
) -> Path:
    """
    Baixa o dataset oficial da família via API REST do Roboflow e extrai em `destino_raw/familia`.
    """
    if familia not in DATASETS_ROBOFLOW:
        raise ValueError(f"Família desconhecida para Roboflow: '{familia}'.")

    spec = DATASETS_ROBOFLOW[familia]
    pasta_destino = Path(destino_raw) / familia

    if _dataset_raw_pronto(pasta_destino, spec["tipo"]) and not forcar_download:
        print(f"[CACHE] Dataset bruto '{familia}' já existe em: {pasta_destino}")
        return pasta_destino

    import requests

    formatos_tentativa = [spec["formato"], *spec.get("formatos_fallback", ())]
    export_link: str | None = None
    formato_usado: str | None = None
    ultimo_erro: str | None = None

    for fmt in formatos_tentativa:
        url = (
            f"https://api.roboflow.com/{spec['workspace']}/{spec['project']}/"
            f"{spec['version']}/{fmt}"
        )
        print(
            f"[ROBOFLOW] Solicitando exportação '{familia}' "
            f"({spec['workspace']}/{spec['project']} v{spec['version']}, formato={fmt})..."
        )
        try:
            resp = requests.get(url, params={"api_key": api_key}, timeout=60)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Erro de rede ao consultar Roboflow para '{familia}' "
                f"({type(exc).__name__})."
            ) from None
        if resp.status_code == 200:
            payload = resp.json()
            link = (payload.get("export") or {}).get("link")
            if link:
                export_link = link
                formato_usado = fmt
                break
            ultimo_erro = f"Resposta sem 'export.link' para formato={fmt}."
        elif resp.status_code in {400, 404}:
            ultimo_erro = f"HTTP {resp.status_code} para formato={fmt}"
            continue
        else:
            raise RuntimeError(
                f"Falha ao consultar Roboflow para '{familia}' "
                f"(HTTP {resp.status_code}). Verifique permissões/versão do dataset."
            )

    if not export_link:
        raise RuntimeError(
            f"Não foi possível obter link de exportação para '{familia}': {ultimo_erro}"
        )

    _limpar_e_recriar_diretorio(pasta_destino)

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_zip:
        caminho_zip = Path(tmp_zip.name)

    try:
        print(f"[DOWNLOAD] Baixando ZIP de '{familia}' (formato={formato_usado})...")
        try:
            with requests.get(export_link, stream=True, timeout=180) as dl:
                dl.raise_for_status()
                with open(caminho_zip, "wb") as f_out:
                    for chunk in dl.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f_out.write(chunk)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Erro ao baixar ZIP do Roboflow para '{familia}' ({type(exc).__name__})."
            ) from None

        with zipfile.ZipFile(caminho_zip, "r") as zf:
            zf.extractall(pasta_destino)
    finally:
        if caminho_zip.exists():
            caminho_zip.unlink()

    print(f"[OK] Dataset '{familia}' extraído em: {pasta_destino}")
    return pasta_destino


def _localizar_origem_detect(diretorio_origem: Path) -> tuple[Path, Path | None, Path | None]:
    """
    Retorna `(dir_imagens_train, dir_labels_train, caminho_data_yaml)` para datasets detect.
    """
    cand_imgs = [
        diretorio_origem / "train" / "images",
        diretorio_origem / "images" / "train",
        diretorio_origem / "train",
        diretorio_origem,
    ]
    dir_imagens = next((c for c in cand_imgs if c.is_dir() and listar_imagens(c)), None)
    if dir_imagens is None:
        raise FileNotFoundError(
            f"Nenhuma imagem de treino encontrada em '{diretorio_origem}'."
        )

    dir_labels = None
    for cand_lbl in (
        diretorio_origem / "train" / "labels",
        diretorio_origem / "labels" / "train",
    ):
        if cand_lbl.is_dir():
            dir_labels = cand_lbl
            break

    caminho_yaml = diretorio_origem / "data.yaml"
    return dir_imagens, dir_labels, caminho_yaml if caminho_yaml.is_file() else None


def _carregar_nomes_yaml(caminho_yaml: Path | None) -> Any:
    if caminho_yaml is None or not caminho_yaml.is_file():
        return {0: "object"}
    conteudo = yaml.safe_load(caminho_yaml.read_text(encoding="utf-8")) or {}
    nomes = conteudo.get("names")
    if isinstance(nomes, list):
        return {i: str(n) for i, n in enumerate(nomes)}
    if isinstance(nomes, dict):
        return nomes
    return {0: "object"}


def preparar_calibracao_detect(
    familia: str,
    diretorio_origem: str | Path,
    diretorio_saida: str | Path,
    quantidade: int = 300,
    seed: int = 42,
    permitir_teste_debug: bool = False,
) -> dict[str, Any]:
    """
    Gera subconjunto de calibração PTQ e `calibracao_<familia>.yaml` para modelos `detect`.
    """
    if familia not in {"detection", "mercosur", "renavam"}:
        raise ValueError(f"Família detect inválida: '{familia}'.")

    origem_validada = validar_sem_data_leakage(
        diretorio_origem, permitir_teste_debug=permitir_teste_debug
    )
    dir_imagens_orig, dir_labels_orig, yaml_orig = _localizar_origem_detect(origem_validada)
    todas_imagens = listar_imagens(dir_imagens_orig)
    selecionadas = amostrar_imagens_deterministico(todas_imagens, quantidade=quantidade, seed=seed)

    base_saida = Path(diretorio_saida)
    pasta_familia = _limpar_e_recriar_diretorio(base_saida / familia)
    dir_imgs_out = pasta_familia / "images" / "train"
    dir_lbls_out = pasta_familia / "labels" / "train"
    dir_imgs_out.mkdir(parents=True, exist_ok=True)
    dir_lbls_out.mkdir(parents=True, exist_ok=True)

    caminhos_copiados: list[str] = []
    labels_copiados = 0
    for img_src in selecionadas:
        img_dst = dir_imgs_out / img_src.name
        shutil.copy2(img_src, img_dst)
        caminhos_copiados.append(str(img_dst.resolve()))

        if dir_labels_orig is not None:
            lbl_src = dir_labels_orig / f"{img_src.stem}.txt"
            if lbl_src.is_file():
                shutil.copy2(lbl_src, dir_lbls_out / lbl_src.name)
                labels_copiados += 1

    lista_txt = pasta_familia / "lista_imagens.txt"
    lista_txt.write_text("\n".join(caminhos_copiados) + "\n", encoding="utf-8")

    nomes_classes = _carregar_nomes_yaml(yaml_orig)
    yaml_out = base_saida / f"calibracao_{familia}.yaml"
    dados_yaml = {
        "path": str(pasta_familia.resolve()),
        "train": "images/train",
        "val": "images/train",
        "names": nomes_classes,
    }
    yaml_out.write_text(yaml.safe_dump(dados_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "familia": familia,
        "tipo": "detect",
        "origem": str(origem_validada),
        "total_disponivel_train": len(todas_imagens),
        "amostradas": len(selecionadas),
        "labels_copiados": labels_copiados,
        "seed": seed,
        "diretorio_imagens": str(dir_imgs_out),
        "lista_imagens": str(lista_txt),
        "yaml": str(yaml_out),
    }


def preparar_calibracao_classify(
    diretorio_origem: str | Path,
    diretorio_saida: str | Path,
    quantidade: int = 300,
    seed: int = 42,
    permitir_teste_debug: bool = False,
) -> dict[str, Any]:
    """
    Gera subconjunto balanceado de calibração PTQ para classificação (`classification`).
    """
    origem_validada = validar_sem_data_leakage(
        diretorio_origem, permitir_teste_debug=permitir_teste_debug
    )
    train_dir = origem_validada / "train"
    if not train_dir.is_dir():
        train_dir = origem_validada

    selecao_por_classe = amostrar_classificacao_balanceada(
        train_dir, quantidade=quantidade, seed=seed
    )
    total_disponivel = sum(
        len(listar_imagens(train_dir / cls_nome)) for cls_nome in selecao_por_classe
    )

    base_saida = Path(diretorio_saida)
    pasta_familia = _limpar_e_recriar_diretorio(base_saida / "classification")

    caminhos_copiados: list[str] = []
    contagem_classes: dict[str, int] = {}

    for cls_nome, imagens_cls in selecao_por_classe.items():
        dst_train = pasta_familia / "train" / cls_nome
        dst_val = pasta_familia / "val" / cls_nome
        dst_train.mkdir(parents=True, exist_ok=True)
        dst_val.mkdir(parents=True, exist_ok=True)

        for img_src in imagens_cls:
            img_dst = dst_train / img_src.name
            shutil.copy2(img_src, img_dst)
            shutil.copy2(img_src, dst_val / img_src.name)
            caminhos_copiados.append(str(img_dst.resolve()))

        contagem_classes[cls_nome] = len(imagens_cls)

    lista_txt = pasta_familia / "lista_imagens.txt"
    lista_txt.write_text("\n".join(caminhos_copiados) + "\n", encoding="utf-8")

    yaml_out = base_saida / "calibracao_classification.yaml"
    dados_yaml = {
        "path": str(pasta_familia.resolve()),
        "train": "train",
        "val": "val",
        "classes": sorted(contagem_classes.keys()),
    }
    yaml_out.write_text(yaml.safe_dump(dados_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "familia": "classification",
        "tipo": "classify",
        "origem": str(origem_validada),
        "total_disponivel_train": total_disponivel,
        "amostradas": sum(contagem_classes.values()),
        "por_classe": contagem_classes,
        "seed": seed,
        "diretorio_dataset": str(pasta_familia),
        "lista_imagens": str(lista_txt),
        "yaml": str(yaml_out),
    }


def _metricas_visuais_crop(imagem: Any) -> dict[str, Any]:
    import cv2

    h, w = imagem.shape[:2]
    gray = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY) if len(imagem.shape) == 3 else imagem
    nitidez = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "largura": int(w),
        "altura": int(h),
        "pixels": int(w * h),
        "luminancia_media": round(float(gray.mean()), 2),
        "contraste_std": round(float(gray.std()), 2),
        "nitidez_laplaciana": round(nitidez, 2),
    }


def executar_experimento_preprocessamento(
    diretorio_detection_train: str | Path,
    diretorio_saida: str | Path,
    num_imagens: int = 20,
    seed: int = 42,
    modelo_deteccao_path: str = "Models/V26/V26Medium/detection.pt",
    modelo_classificacao_path: str = "Models/V26/V26Nano/classification.pt",
    modelo_piv_path: str = "Models/V26/V26Medium/mercosur.pt",
    modelo_renavam_path: str = "Models/V26/V26Medium/renavam.pt",
    device: str = "cpu",
    permitir_teste_debug: bool = False,
) -> dict[str, Any]:
    """
    Compara 20 crops extraídos do `train/` de detecção com vs. sem pré-processamento
    do pipeline (`corrigir_perspectiva_placa` + `aplicar_melhorias_condicionais`).
    """
    import cv2
    from Functions.cache_modelos import carregar_modelo_com_cache
    from Functions.corrigir_perspectiva import corrigir_perspectiva_placa
    from Functions.melhorar_qualidade_placa import aplicar_melhorias_condicionais
    from pipeline import (
        PlacaForaDoCarroException,
        classificar_tipo_placa,
        detectar_e_ler_caracteres,
        detectar_e_validar_placa,
    )

    origem_validada = validar_sem_data_leakage(
        diretorio_detection_train, permitir_teste_debug=permitir_teste_debug
    )
    dir_imagens_orig, _, _ = _localizar_origem_detect(origem_validada)
    todas_imagens = listar_imagens(dir_imagens_orig)
    pool_candidatas = amostrar_imagens_deterministico(
        todas_imagens, quantidade=min(len(todas_imagens), max(num_imagens * 3, num_imagens)), seed=seed
    )

    out_dir = Path(diretorio_saida)
    dir_cru = _limpar_e_recriar_diretorio(out_dir / "variante_a_cru")
    dir_pipe = _limpar_e_recriar_diretorio(out_dir / "variante_b_pipeline")

    modelo_det = carregar_modelo_com_cache(modelo_deteccao_path, task="detect")
    modelo_cls = carregar_modelo_com_cache(modelo_classificacao_path, task="classify")
    modelo_piv = carregar_modelo_com_cache(modelo_piv_path, task="detect")
    modelo_renavam = carregar_modelo_com_cache(modelo_renavam_path, task="detect")

    amostras: list[dict[str, Any]] = []
    descartadas = 0

    for img_path in pool_candidatas:
        if len(amostras) >= num_imagens:
            break

        img = cv2.imread(str(img_path))
        if img is None:
            descartadas += 1
            continue

        try:
            crop_cru, _, _, conf_det = detectar_e_validar_placa(
                img, modelo_det, salvar_resultados=False, device=device
            )
        except (PlacaForaDoCarroException, ValueError):
            descartadas += 1
            continue

        crop_persp = corrigir_perspectiva_placa(
            crop_cru, aplicar_sempre=False, threshold_angulo=3.0, debug=False
        )
        crop_pipe = aplicar_melhorias_condicionais(crop_persp, conf_det)

        nome_arq = f"{len(amostras) + 1:02d}_{img_path.stem}.jpg"
        cv2.imwrite(str(dir_cru / nome_arq), crop_cru)
        cv2.imwrite(str(dir_pipe / nome_arq), crop_pipe)

        tipo_cru, conf_cls_cru = classificar_tipo_placa(crop_cru, modelo_cls, device=device)
        placa_cru, val_cru, conf_ocr_cru, bruta_cru = detectar_e_ler_caracteres(
            crop_cru, tipo_cru, modelo_piv, modelo_renavam, salvar_resultados=False, device=device
        )

        tipo_pipe, conf_cls_pipe = classificar_tipo_placa(crop_pipe, modelo_cls, device=device)
        placa_pipe, val_pipe, conf_ocr_pipe, bruta_pipe = detectar_e_ler_caracteres(
            crop_pipe, tipo_pipe, modelo_piv, modelo_renavam, salvar_resultados=False, device=device
        )

        m_cru = _metricas_visuais_crop(crop_cru)
        m_pipe = _metricas_visuais_crop(crop_pipe)

        amostras.append(
            {
                "indice": len(amostras) + 1,
                "imagem_origem": img_path.name,
                "arquivo_crop": nome_arq,
                "conf_deteccao": round(float(conf_det), 4),
                "alterado_pelo_preprocessamento": m_cru["largura"] != m_pipe["largura"]
                or m_cru["altura"] != m_pipe["altura"]
                or abs(m_cru["nitidez_laplaciana"] - m_pipe["nitidez_laplaciana"]) > 0.01,
                "variante_a_cru": {
                    **m_cru,
                    "tipo": tipo_cru,
                    "conf_classificacao": round(float(conf_cls_cru), 4),
                    "placa": placa_cru,
                    "placa_bruta": bruta_cru,
                    "valida_regex": bool(val_cru),
                    "conf_media_ocr": round(float(conf_ocr_cru), 4),
                },
                "variante_b_pipeline": {
                    **m_pipe,
                    "tipo": tipo_pipe,
                    "conf_classificacao": round(float(conf_cls_pipe), 4),
                    "placa": placa_pipe,
                    "placa_bruta": bruta_pipe,
                    "valida_regex": bool(val_pipe),
                    "conf_media_ocr": round(float(conf_ocr_pipe), 4),
                },
            }
        )

    n = len(amostras) or 1
    sumario = {
        "total_amostras": len(amostras),
        "descartadas_deteccao": descartadas,
        "crops_modificados_condicionalmente": sum(
            1 for a in amostras if a["alterado_pelo_preprocessamento"]
        ),
        "variante_a_cru": {
            "validas_regex": sum(1 for a in amostras if a["variante_a_cru"]["valida_regex"]),
            "conf_media_ocr": round(
                sum(a["variante_a_cru"]["conf_media_ocr"] for a in amostras) / n, 4
            ),
            "conf_media_classificacao": round(
                sum(a["variante_a_cru"]["conf_classificacao"] for a in amostras) / n, 4
            ),
            "nitidez_media": round(
                sum(a["variante_a_cru"]["nitidez_laplaciana"] for a in amostras) / n, 2
            ),
            "pixels_medios": round(
                sum(a["variante_a_cru"]["pixels"] for a in amostras) / n, 1
            ),
        },
        "variante_b_pipeline": {
            "validas_regex": sum(1 for a in amostras if a["variante_b_pipeline"]["valida_regex"]),
            "conf_media_ocr": round(
                sum(a["variante_b_pipeline"]["conf_media_ocr"] for a in amostras) / n, 4
            ),
            "conf_media_classificacao": round(
                sum(a["variante_b_pipeline"]["conf_classificacao"] for a in amostras) / n, 4
            ),
            "nitidez_media": round(
                sum(a["variante_b_pipeline"]["nitidez_laplaciana"] for a in amostras) / n, 2
            ),
            "pixels_medios": round(
                sum(a["variante_b_pipeline"]["pixels"] for a in amostras) / n, 1
            ),
        },
        "divergencias_leitura": sum(
            1 for a in amostras if a["variante_a_cru"]["placa"] != a["variante_b_pipeline"]["placa"]
        ),
    }

    relatorio = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "device": device,
        "sumario": sumario,
        "amostras": amostras,
    }
    relatorio_path = out_dir / "comparativo_preprocessamento.json"
    relatorio_path.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"EXPERIMENTO DE PRÉ-PROCESSAMENTO ({len(amostras)} crops do train/ de detecção)")
    print("=" * 72)
    print(
        f"Variante A (cru):      regex_validas={sumario['variante_a_cru']['validas_regex']}/{len(amostras)} | "
        f"conf_ocr={sumario['variante_a_cru']['conf_media_ocr']:.4f} | "
        f"nitidez={sumario['variante_a_cru']['nitidez_media']} | "
        f"pixels={sumario['variante_a_cru']['pixels_medios']}"
    )
    print(
        f"Variante B (pipeline): regex_validas={sumario['variante_b_pipeline']['validas_regex']}/{len(amostras)} | "
        f"conf_ocr={sumario['variante_b_pipeline']['conf_media_ocr']:.4f} | "
        f"nitidez={sumario['variante_b_pipeline']['nitidez_media']} | "
        f"pixels={sumario['variante_b_pipeline']['pixels_medios']}"
    )
    print(
        f"Crops alterados condicionalmente: {sumario['crops_modificados_condicionalmente']}/{len(amostras)} | "
        f"Divergências de leitura: {sumario['divergencias_leitura']}"
    )
    print(f"Relatório salvo em: {relatorio_path}")
    return relatorio


def executar_preparo(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"
    cal_dir = output_dir / "calibracao"

    origens_explicitas = {
        "detection": args.origem_detection,
        "classification": args.origem_classification,
        "mercosur": args.origem_mercosur,
        "renavam": args.origem_renavam,
    }

    if args.dry_run:
        resumo_dry = []
        for familia in args.familias:
            spec = DATASETS_ROBOFLOW[familia]
            origem = origens_explicitas[familia] or str(raw_dir / familia)
            resumo_dry.append(
                {
                    "familia": familia,
                    "roboflow": f"{spec['workspace']}/{spec['project']} v{spec['version']} ({spec['formato']})",
                    "origem_prevista": origem,
                    "saida_yaml": str(cal_dir / f"calibracao_{familia}.yaml"),
                    "quantidade": args.quantidade,
                    "seed": args.seed,
                }
            )
            print(
                f"[DRY-RUN] {familia}: {spec['workspace']}/{spec['project']} v{spec['version']} "
                f"-> {cal_dir / f'calibracao_{familia}.yaml'} (n={args.quantidade}, seed={args.seed})"
            )
        return {"modo": "dry_run", "itens": resumo_dry}

    cal_dir.mkdir(parents=True, exist_ok=True)
    api_key = carregar_api_key_roboflow() if args.baixar_roboflow else None

    origens_resolvidas: dict[str, Path] = {}
    resultados_familias: dict[str, Any] = {}

    for familia in args.familias:
        if origens_explicitas[familia]:
            origem = Path(origens_explicitas[familia])
        elif args.baixar_roboflow:
            assert api_key is not None
            origem = baixar_dataset_roboflow(
                familia=familia,
                destino_raw=raw_dir,
                api_key=api_key,
                forcar_download=args.forcar_download,
            )
        else:
            origem = raw_dir / familia

        origens_resolvidas[familia] = origem
        if familia == "classification":
            res = preparar_calibracao_classify(
                diretorio_origem=origem,
                diretorio_saida=cal_dir,
                quantidade=args.quantidade,
                seed=args.seed,
                permitir_teste_debug=args.permitir_teste_debug,
            )
        else:
            res = preparar_calibracao_detect(
                familia=familia,
                diretorio_origem=origem,
                diretorio_saida=cal_dir,
                quantidade=args.quantidade,
                seed=args.seed,
                permitir_teste_debug=args.permitir_teste_debug,
            )
        resultados_familias[familia] = res
        print(
            f"[CALIBRAÇÃO] {familia}: {res['amostradas']}/{res['total_disponivel_train']} imgs -> {res['yaml']}"
        )

    experimento_resumo = None
    if args.comparar_preprocessamento > 0:
        origem_det = origens_resolvidas.get("detection") or (raw_dir / "detection")
        experimento_resumo = executar_experimento_preprocessamento(
            diretorio_detection_train=origem_det,
            diretorio_saida=output_dir / "experimento_preprocessamento",
            num_imagens=args.comparar_preprocessamento,
            seed=args.seed,
            device=args.device,
            permitir_teste_debug=args.permitir_teste_debug,
        )

    resumo_final = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "quantidade": args.quantidade,
        "seed": args.seed,
        "familias": resultados_familias,
        "experimento_preprocessamento_sumario": (
            experimento_resumo["sumario"] if experimento_resumo else None
        ),
    }
    resumo_path = cal_dir / "resumo_calibracao.json"
    resumo_path.write_text(json.dumps(resumo_final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RESUMO] Salvo em: {resumo_path}")
    return resumo_final


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepara conjuntos de calibração INT8 (PTQ) por etapa a partir dos splits "
            "train/ do Roboflow, sem tocar em Dataset/Test/."
        )
    )
    parser.add_argument(
        "--familias",
        nargs="+",
        choices=FAMILIAS,
        default=list(FAMILIAS),
        help="Famílias para gerar calibração (padrão: todas as 4).",
    )
    parser.add_argument(
        "--output-dir",
        default="Dataset/Quantizacao",
        help="Diretório base de saída (padrão: Dataset/Quantizacao).",
    )
    parser.add_argument(
        "--quantidade",
        type=int,
        default=300,
        help="Número de imagens amostradas por família (padrão: 300).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória determinística para amostragem (padrão: 42).",
    )
    parser.add_argument(
        "--baixar-roboflow",
        action="store_true",
        help="Baixa datasets via API do Roboflow usando ROBOFLOW_API_KEY do .env.",
    )
    parser.add_argument(
        "--forcar-download",
        action="store_true",
        help="Força novo download mesmo se Dataset/Quantizacao/raw/<familia> já existir.",
    )
    parser.add_argument("--origem-detection", default=None, help="Diretório local opcional de detection.")
    parser.add_argument("--origem-classification", default=None, help="Diretório local opcional de classification.")
    parser.add_argument("--origem-mercosur", default=None, help="Diretório local opcional de mercosur.")
    parser.add_argument("--origem-renavam", default=None, help="Diretório local opcional de renavam.")
    parser.add_argument(
        "--comparar-preprocessamento",
        type=int,
        default=0,
        help="Se > 0, roda experimento comparando N crops crus vs. pré-processados pelo pipeline.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Dispositivo para o experimento de pré-processamento (padrão: cpu).",
    )
    parser.add_argument(
        "--permitir-teste-debug",
        action="store_true",
        help="Desativa bloqueio anti-data leakage (uso exclusivo para testes/debug).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exibe o plano de preparo sem baixar nem copiar arquivos.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = criar_parser()
    args = parser.parse_args(argv)
    try:
        executar_preparo(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
