"""
Gera as novas figuras IEEE em português (300 DPI, PNG + PDF vetorial) para o TCC02 (T6-05):
  1. curva_limiar_hsv_pt.{png,pdf}     (a partir de t6_04_limiar_hsv/sweep_limiar_hsv.csv)
  2. fronteira_pareto_pt.{png,pdf}     (a partir de c4_02_pareto/pareto_resultados.csv)
  3. comparativo_yolo26_ocr_pt.{png,pdf} (a partir de c5_03_yolo26_ocr/comparativo_resumo.csv)

Padrão visual IEEE Access/UNIFEI:
  - Sem título embutido nem bordas externas;
  - Eixos com palavras descritivas e unidade entre parênteses;
  - Vírgula decimal em português e fontes embutidas (Type 42 no PDF);
  - Subfiguras rotuladas com (a) e (b) centralizados abaixo.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }
)

ROTULOS_BRACOS_OCR = {
    "baseline_m_n_m_m": "Pipeline Base\n(M-N-M-M)",
    "otimizado_n_n_n_n_hsv": "Pipeline Embarcado\n(N-N-N-N + HSV)",
    "yolo26_ocr_puro_full": "YOLO26-OCR Zero-Shot\n(Imagem Inteira)",
    "yolo26_ocr_puro_crop": "YOLO26-OCR Zero-Shot\n(Recorte Placa)",
    "yolo26_ocr_ft_full": "YOLO26-OCR Fine-Tuned\n(Imagem Inteira)",
    "yolo26_ocr_ft_crop": "YOLO26-OCR Fine-Tuned\n(Recorte Placa)",
}

CORES_PRESETS = {
    "M-N-M-M": "#0F4C81",
    "S-N-S-S": "#2A9D8F",
    "N-N-S-S": "#E76F51",
    "N-N-N-N": "#6D28D9",
}


def fmt_pt(valor: float, casas: int = 1) -> str:
    """Formata número com vírgula decimal."""
    return f"{valor:.{casas}f}".replace(".", ",")


def _ler_csv(caminho: str | Path) -> list[dict[str, str]]:
    path = Path(caminho)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {path}")
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def _salvar_e_espelhar(
    fig: plt.Figure,
    nome_base: str,
    out_dir: Path,
    mirror_dir: Path | None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gerados: list[Path] = []
    for ext in ("png", "pdf"):
        destino = out_dir / f"{nome_base}.{ext}"
        fig.savefig(
            destino,
            format=ext,
            dpi=300,
            facecolor="#ffffff",
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.04,
        )
        gerados.append(destino)
        if mirror_dir is not None:
            mirror_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destino, mirror_dir / destino.name)
    plt.close(fig)
    return gerados


def gerar_figura_limiar_hsv(
    hsv_csv: str | Path,
    out_dir: Path,
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Gera `curva_limiar_hsv_pt.{png,pdf}` com acurácia e custo computacional."""
    linhas = _ler_csv(hsv_csv)
    hibridos = [r for r in linhas if float(r["limiar_confianca"]) <= 1.0]
    yolo_puro = next((r for r in linhas if float(r["limiar_confianca"]) > 1.0), None)
    otimo = next((r for r in hibridos if str(r.get("ponto_otimo", "")).lower() == "true"), None)

    limiares = np.array([float(r["limiar_confianca"]) for r in hibridos])
    cls_pct = np.array([float(r["cls_pct"]) for r in hibridos])
    e2e_pct = np.array([float(r["acuracia_e2e_pct"]) for r in hibridos])
    fallback_pct = np.array([float(r["fallback_pct"]) for r in hibridos])
    lat_ms = np.array([float(r["latencia_etapa2_media_ms"]) for r in hibridos])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), facecolor="#ffffff")
    fig.subplots_adjust(wspace=0.38, bottom=0.22)

    # Subfigura (a): Acurácia de classificação e E2E vs. limiar
    ax1.plot(
        limiares,
        cls_pct,
        marker="o",
        markersize=4.2,
        linewidth=1.6,
        color="#0F4C81",
        label="Classificação HSV+YOLO",
    )
    ax1.plot(
        limiares,
        e2e_pct,
        marker="s",
        markersize=4.0,
        linewidth=1.5,
        color="#2A9D8F",
        label="Acurácia Ponta a Ponta",
    )
    if yolo_puro is not None:
        y_cls = float(yolo_puro["cls_pct"])
        ax1.axhline(
            y_cls,
            color="#64748B",
            linestyle="--",
            linewidth=1.1,
            label=f"Referência YOLO Puro ({fmt_pt(y_cls, 1)}%)",
        )
    if otimo is not None:
        x_ot = float(otimo["limiar_confianca"])
        y_ot = float(otimo["cls_pct"])
        ax1.axvline(x_ot, color="#D97706", linestyle=":", linewidth=1.2)
        ax1.scatter([x_ot], [y_ot], s=55, color="#D97706", zorder=6)
        ax1.annotate(
            f"Ótimo ({fmt_pt(x_ot, 2)})\n{fmt_pt(y_ot, 1)}%",
            xy=(x_ot, y_ot),
            xytext=(max(0.03, x_ot - 0.34), y_ot - 10.5),
            fontsize=7.3,
            fontweight="bold",
            color="#92400E",
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9),
        )

    ax1.axvline(0.80, color="#475569", linestyle="-.", linewidth=0.9, alpha=0.65)
    ax1.set_xlabel("Limiar de Confiança HSV (adimensional)")
    ax1.set_ylabel("Acurácia (%)")
    ax1.set_xlim(-0.03, 1.00)
    y_min = max(0.0, float(min(e2e_pct.min(), cls_pct.min())) - 4.0)
    y_max = 102.0
    ax1.set_ylim(y_min, y_max)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_pt(x, 1)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: fmt_pt(y, 0)))
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="center left",
        bbox_to_anchor=(0.02, 0.48),
        frameon=True,
        framealpha=0.94,
        edgecolor="#CBD5E1",
    )
    ax1.text(0.5, -0.27, "(a)", transform=ax1.transAxes, ha="center", va="top", fontsize=8.5)

    # Subfigura (b): Taxa de fallback e Latência da Etapa 2
    cor_fb = "#B91C1C"
    cor_lat = "#0F4C81"
    l1 = ax2.plot(
        limiares,
        fallback_pct,
        marker="^",
        markersize=4.2,
        linewidth=1.6,
        color=cor_fb,
        label="Acionamento Fallback YOLO",
    )
    ax2.set_xlabel("Limiar de Confiança HSV (adimensional)")
    ax2.set_ylabel("Acionamento de Fallback YOLO (%)", color=cor_fb)
    ax2.tick_params(axis="y", labelcolor=cor_fb)
    ax2.set_xlim(-0.03, 1.00)
    ax2.set_ylim(-3.0, 105.0)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_pt(x, 1)))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: fmt_pt(y, 0)))
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    l2 = ax2r.plot(
        limiares,
        lat_ms,
        marker="D",
        markersize=3.8,
        linewidth=1.5,
        linestyle="--",
        color=cor_lat,
        label="Latência Média da Etapa 2",
    )
    if yolo_puro is not None:
        ax2r.axhline(
            float(yolo_puro["latencia_etapa2_media_ms"]),
            color="#64748B",
            linestyle=":",
            linewidth=1.0,
        )
    ax2r.set_ylabel("Latência Média da Etapa 2 (ms)", color=cor_lat)
    ax2r.tick_params(axis="y", labelcolor=cor_lat)
    ax2r.set_ylim(0.0, max(float(lat_ms.max()), 1.0) * 1.15)
    ax2r.yaxis.set_major_formatter(FuncFormatter(lambda y, _: fmt_pt(y, 1)))
    ax2r.spines["top"].set_visible(False)

    if otimo is not None:
        ax2.axvline(float(otimo["limiar_confianca"]), color="#D97706", linestyle=":", linewidth=1.2)
    ax2.axvline(0.80, color="#475569", linestyle="-.", linewidth=0.9, alpha=0.65)

    linhas_leg = l1 + l2
    rotulos_leg = [ln.get_label() for ln in linhas_leg]
    ax2.legend(
        linhas_leg,
        rotulos_leg,
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        edgecolor="#CBD5E1",
    )
    ax2.text(0.5, -0.27, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=8.5)

    return _salvar_e_espelhar(fig, "curva_limiar_hsv_pt", out_dir, mirror_dir)


def gerar_figura_pareto(
    pareto_csv: str | Path,
    out_dir: Path,
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Gera `fronteira_pareto_pt.{png,pdf}` com as 24 configurações e curva não-dominada."""
    linhas = _ler_csv(pareto_csv)

    fig, ax = plt.subplots(figsize=(7.16, 3.35), facecolor="#ffffff")

    for preset, cor in CORES_PRESETS.items():
        for modo, marker in [("yolo", "o"), ("hsv", "^")]:
            sub = [
                r
                for r in linhas
                if r["preset"] == preset and r["modo_classificacao"] == modo
            ]
            if not sub:
                continue
            xs = [float(r["latencia_media_ms"]) for r in sub]
            ys = [float(r["ocr_pct"]) for r in sub]
            rot_modo = "YOLO" if modo == "yolo" else "HSV + Fallback"
            ax.scatter(
                xs,
                ys,
                color=cor,
                marker=marker,
                s=46,
                alpha=0.88,
                edgecolors="#0F172A",
                linewidths=0.5,
                label=f"{preset} ({rot_modo})",
                zorder=4,
            )

    pareto = sorted(
        [r for r in linhas if str(r.get("na_fronteira_pareto", "")).lower() == "true"],
        key=lambda r: float(r["latencia_media_ms"]),
    )
    if pareto:
        px = [float(r["latencia_media_ms"]) for r in pareto]
        py = [float(r["ocr_pct"]) for r in pareto]
        ax.plot(
            px,
            py,
            color="#0F172A",
            linestyle="--",
            linewidth=1.5,
            zorder=3,
            label="Fronteira de Pareto",
        )
        ax.scatter(
            px,
            py,
            facecolors="none",
            edgecolors="#D97706",
            s=115,
            linewidths=1.5,
            zorder=5,
        )
        deslocamentos = {
            ("N-N-N-N", "hsv", "320"): (18, -4),
            ("N-N-N-N", "hsv", "416"): (44, -20),
            ("N-N-S-S", "hsv", "416"): (28, -2),
            ("N-N-N-N", "hsv", "640"): (24, -14),
            ("N-N-N-N", "yolo", "640"): (18, 6),
        }
        for r in pareto:
            chave = (r["preset"], r["modo_classificacao"], r["imgsz_ocr"])
            dx, dy = deslocamentos.get(chave, (12, 4))
            x = float(r["latencia_media_ms"])
            y = float(r["ocr_pct"])
            fps = float(r["fps"])
            mb = float(r["tamanho_modelos_mb"])
            modo_txt = "HSV" if r["modo_classificacao"] == "hsv" else "YOLO"
            texto = (
                f"{r['preset']} {modo_txt} ({r['imgsz_ocr']})\n"
                f"{fmt_pt(y, 1)}% | {fmt_pt(fps, 1)} FPS | {fmt_pt(mb, 1)} MiB"
            )
            ax.annotate(
                texto,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.0,
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FFFBEB", ec="#F59E0B", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.8),
                zorder=6,
            )

    # Anotar também o melhor ponto M-N-M-M para referência visual
    melhor_m = max(
        [r for r in linhas if r["preset"] == "M-N-M-M"],
        key=lambda r: float(r["ocr_pct"]),
        default=None,
    )
    if melhor_m is not None:
        xm = float(melhor_m["latencia_media_ms"])
        ym = float(melhor_m["ocr_pct"])
        mb_m = float(melhor_m["tamanho_modelos_mb"])
        ax.annotate(
            f"M-N-M-M HSV ({melhor_m['imgsz_ocr']})\n{fmt_pt(ym, 1)}% | {fmt_pt(xm, 1)} ms | {fmt_pt(mb_m, 1)} MiB",
            xy=(xm, ym),
            xytext=(-130, 22),
            textcoords="offset points",
            fontsize=7.0,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#94A3B8", lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
            zorder=6,
        )

    ax.set_xlabel("Latência Média Ponta a Ponta em CPU (ms)")
    ax.set_ylabel("Acurácia Estrita Ponta a Ponta (%)")
    ax.set_xlim(65, float(max(float(r["latencia_media_ms"]) for r in linhas)) + 45)
    ax.set_ylim(33.0, 69.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: fmt_pt(y, 0)))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        ncol=2,
        fontsize=6.9,
        frameon=True,
        framealpha=0.94,
        edgecolor="#CBD5E1",
    )

    return _salvar_e_espelhar(fig, "fronteira_pareto_pt", out_dir, mirror_dir)


def gerar_figura_comparativo_yolo26_ocr(
    yolo_ocr_csv: str | Path,
    out_dir: Path,
    mirror_dir: Path | None = None,
) -> list[Path]:
    """Gera `comparativo_yolo26_ocr_pt.{png,pdf}` com acurácia e latência/peso dos 6 braços."""
    linhas = _ler_csv(yolo_ocr_csv)
    ordem = [
        "baseline_m_n_m_m",
        "otimizado_n_n_n_n_hsv",
        "yolo26_ocr_puro_crop",
        "yolo26_ocr_puro_full",
        "yolo26_ocr_ft_crop",
        "yolo26_ocr_ft_full",
    ]
    mapa = {r["braco"]: r for r in linhas}
    ordenadas = [mapa[k] for k in ordem if k in mapa]
    for r in linhas:
        if r not in ordenadas:
            ordenadas.append(r)

    rotulos = [ROTULOS_BRACOS_OCR.get(r["braco"], r["braco"]) for r in ordenadas]
    acc_global = [float(r["ocr_pct"]) for r in ordenadas]
    acc_merc = [float(r["mercosul_pct"]) for r in ordenadas]
    acc_ant = [float(r["antigo_pct"]) for r in ordenadas]
    lat_ms = [float(r["latencia_media_ms"]) for r in ordenadas]
    fps_vals = [float(r["fps"]) for r in ordenadas]
    mb_vals = [float(r["tamanho_modelos_mb"]) for r in ordenadas]
    cer_vals = [float(r["cer_medio_global"]) for r in ordenadas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.60), facecolor="#ffffff")
    fig.subplots_adjust(wspace=0.40, bottom=0.18, top=0.87)

    # Subfigura (a): Acurácia horizontal agrupada (ordem top->bottom casa com a legenda)
    y_pos = np.arange(len(ordenadas))
    h = 0.25
    ax1.barh(y_pos - h, acc_global, height=h, color="#0F4C81", label="Global (172)")
    ax1.barh(y_pos, acc_merc, height=h, color="#2A9D8F", label="Mercosul (71)")
    ax1.barh(y_pos + h, acc_ant, height=h, color="#E76F51", label="RENAVAM (100)")

    for idx, val in enumerate(acc_global):
        ax1.text(
            val + 1.2,
            idx - h,
            f"{fmt_pt(val, 1)}%",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="bold",
            color="#0F172A",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(rotulos, fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Acurácia Estrita Ponta a Ponta (%)")
    ax1.set_xlim(0.0, 112.0)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_pt(x, 0)))
    ax1.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=6.9,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CBD5E1",
        columnspacing=1.0,
        handletextpad=0.4,
    )
    ax1.text(0.5, -0.19, "(a)", transform=ax1.transAxes, ha="center", va="top", fontsize=8.5)

    # Subfigura (b): Latência Média + FPS + Tamanho (MiB) + CER
    cores_lat = [
        "#475569" if "baseline" in r["braco"] else ("#2A9D8F" if "otimizado" in r["braco"] else "#1D4ED8")
        for r in ordenadas
    ]
    ax2.barh(y_pos, lat_ms, height=0.56, color=cores_lat, edgecolor="#0F172A", linewidth=0.5)
    max_lat = max(lat_ms) if lat_ms else 600.0
    for idx, (lat, fps, mb, cer) in enumerate(zip(lat_ms, fps_vals, mb_vals, cer_vals)):
        ax2.text(
            lat + max_lat * 0.02,
            idx,
            f"{fmt_pt(lat, 1)} ms ({fmt_pt(fps, 1)} FPS)\n{fmt_pt(mb, 1)} MiB | CER {fmt_pt(cer, 3)}",
            va="center",
            ha="left",
            fontsize=6.5,
            color="#1E293B",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in ordenadas])
    ax2.invert_yaxis()
    ax2.set_xlabel("Latência Média Ponta a Ponta em CPU (ms)")
    ax2.set_xlim(0.0, max_lat * 1.62)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_pt(x, 0)))
    ax2.grid(True, axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(0.5, -0.19, "(b)", transform=ax2.transAxes, ha="center", va="top", fontsize=8.5)

    return _salvar_e_espelhar(fig, "comparativo_yolo26_ocr_pt", out_dir, mirror_dir)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera as 3 figuras IEEE em português para a Seção IV do TCC02 (T6-05)."
    )
    parser.add_argument(
        "--hsv-csv",
        default="Benchmark/resultados_experimentos/t6_04_limiar_hsv/sweep_limiar_hsv.csv",
    )
    parser.add_argument(
        "--pareto-csv",
        default="Benchmark/resultados_experimentos/c4_02_pareto/pareto_resultados.csv",
    )
    parser.add_argument(
        "--yolo-ocr-csv",
        default="Benchmark/resultados_experimentos/c5_03_yolo26_ocr/comparativo_resumo.csv",
    )
    parser.add_argument("--out-dir", default="TCC02/imagens_pt")
    parser.add_argument("--mirror-dir", default="TCC02/ECO_artigo_TCC02/imagens_pt")
    parser.add_argument(
        "--figuras",
        nargs="+",
        default=["hsv", "pareto", "yolo_ocr"],
        choices=["hsv", "pareto", "yolo_ocr"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.out_dir)
    mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None

    gerados: list[Path] = []
    if "hsv" in args.figuras:
        gerados.extend(gerar_figura_limiar_hsv(args.hsv_csv, out_dir, mirror_dir))
    if "pareto" in args.figuras:
        gerados.extend(gerar_figura_pareto(args.pareto_csv, out_dir, mirror_dir))
    if "yolo_ocr" in args.figuras:
        gerados.extend(
            gerar_figura_comparativo_yolo26_ocr(args.yolo_ocr_csv, out_dir, mirror_dir)
        )

    for caminho in gerados:
        print(f"Gerado: {caminho}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
