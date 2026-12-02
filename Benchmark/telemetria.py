"""
Utilitários neutros de tamanho em disco, memória (RAM/VRAM) e telemetria térmica/energética.

Este módulo pertence à camada agnóstica de domínio de ``Benchmark/`` e não
conhece pipelines, classes visuais ou famílias específicas de modelos.
"""

from __future__ import annotations

import re
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

_RE_TEGRA_TEMP = re.compile(r"([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C")
_RE_TEGRA_VDD = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW(?:/(\d+)mW)?")
_RE_TEGRA_RAM = re.compile(r"RAM\s+(\d+)/(\d+)MB")
_RE_TEGRA_GPU = re.compile(r"GR3D_FREQ\s+(\d+)%")
_RE_VCGEN_TEMP = re.compile(r"temp\s*=\s*(-?\d+(?:\.\d+)?)\s*'?C", re.IGNORECASE)
_RE_VCGEN_THROTTLED = re.compile(r"throttled\s*=\s*(0x[0-9a-fA-F]+|\d+)", re.IGNORECASE)


def calcular_tamanho_em_disco_mb(caminhos: Iterable[str | Path]) -> float:
    """
    Soma o tamanho em disco (MiB) de arquivos ou diretórios (ex.: NCNN)
    deduplicando caminhos repetidos.
    """
    total_bytes = 0
    vistos: set[Path] = set()
    for caminho in caminhos:
        p = Path(caminho)
        chave = p.resolve() if p.exists() else p
        if chave in vistos:
            continue
        vistos.add(chave)
        if p.is_file():
            total_bytes += p.stat().st_size
        elif p.is_dir():
            total_bytes += sum(arq.stat().st_size for arq in p.rglob("*") if arq.is_file())
    return round(total_bytes / (1024.0 * 1024.0), 2)


def medir_memoria_processo() -> dict[str, float | None]:
    """
    Mede o uso de memória RAM (RSS e pico VmHWM) e VRAM CUDA (alocada e pico).
    """
    ram_rss_mb: float | None = None
    ram_pico_mb: float | None = None

    status_proc = Path("/proc/self/status")
    if status_proc.is_file():
        try:
            for linha in status_proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if linha.startswith("VmRSS:"):
                    ram_rss_mb = round(int(linha.split()[1]) / 1024.0, 2)
                elif linha.startswith("VmHWM:"):
                    ram_pico_mb = round(int(linha.split()[1]) / 1024.0, 2)
        except (OSError, ValueError, IndexError):
            pass

    if ram_rss_mb is None or ram_pico_mb is None:
        uso = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        fator = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        pico_rusage = round(uso / fator, 2)
        if ram_rss_mb is None:
            ram_rss_mb = pico_rusage
        if ram_pico_mb is None:
            ram_pico_mb = pico_rusage

    vram_alocada_mb: float | None = None
    vram_pico_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            vram_alocada_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
            vram_pico_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except (ImportError, RuntimeError):
        pass

    return {
        "ram_rss_mb": ram_rss_mb,
        "ram_pico_mb": ram_pico_mb,
        "vram_alocada_mb": vram_alocada_mb,
        "vram_pico_mb": vram_pico_mb,
    }


def resetar_pico_vram() -> None:
    """Reinicia os contadores de pico de VRAM CUDA quando disponíveis."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except (ImportError, RuntimeError):
        pass


def parsear_linha_tegrastats(linha: str) -> dict[str, Any]:
    """
    Extrai temperatura (°C), potência total (W), RAM (MB) e uso de GPU (%) de
    uma linha gerada pelo utilitário ``tegrastats`` da NVIDIA Jetson.
    """
    temps = [
        float(val)
        for sensor, val in _RE_TEGRA_TEMP.findall(linha)
        if sensor.lower() in {"cpu", "gpu", "tj", "soc0", "soc1", "soc2"}
        or -20.0 < float(val) < 130.0
    ]
    if not temps:
        temps = [float(val) for _, val in _RE_TEGRA_TEMP.findall(linha) if -20.0 < float(val) < 130.0]

    potencia_w: float | None = None
    m_vdd = _RE_TEGRA_VDD.search(linha)
    if m_vdd:
        potencia_w = round(int(m_vdd.group(1)) / 1000.0, 3)

    ram_usada_mb: int | None = None
    m_ram = _RE_TEGRA_RAM.search(linha)
    if m_ram:
        ram_usada_mb = int(m_ram.group(1))

    gpu_uso_pct: int | None = None
    m_gpu = _RE_TEGRA_GPU.search(linha)
    if m_gpu:
        gpu_uso_pct = int(m_gpu.group(1))

    return {
        "temp_c": round(max(temps), 2) if temps else None,
        "potencia_w": potencia_w,
        "ram_usada_mb": ram_usada_mb,
        "gpu_uso_pct": gpu_uso_pct,
    }


def parsear_saida_vcgencmd_temp(saida: str) -> float | None:
    """Extrai temperatura em °C da saída de ``vcgencmd measure_temp``."""
    m = _RE_VCGEN_TEMP.search(saida)
    if not m:
        return None
    return round(float(m.group(1)), 2)


def parsear_throttled_vcgencmd(saida: str) -> bool | None:
    """Interpreta flags de ``vcgencmd get_throttled`` (True quando bitmask != 0)."""
    m = _RE_VCGEN_THROTTLED.search(saida)
    if not m:
        return None
    bruto = m.group(1)
    valor = int(bruto, 16) if bruto.lower().startswith("0x") else int(bruto)
    return valor != 0


def ler_temperatura_thermal_sysfs(base_dir: Path = Path("/sys/class/thermal")) -> float | None:
    """Lê a maior temperatura plausível (°C) das zonas térmicas Linux sysfs."""
    if not base_dir.is_dir():
        return None

    leituras: list[float] = []
    for zona in sorted(base_dir.glob("thermal_zone*")):
        arq_temp = zona / "temp"
        if not arq_temp.is_file():
            continue
        try:
            bruto = arq_temp.read_text(encoding="utf-8", errors="ignore").strip()
            valor_c = float(bruto) / 1000.0 if abs(float(bruto)) > 200.0 else float(bruto)
            if -20.0 < valor_c < 130.0:
                leituras.append(valor_c)
        except (OSError, ValueError):
            continue

    return round(max(leituras), 2) if leituras else None


def detectar_backend_telemetria() -> str:
    """Seleciona automaticamente o backend de telemetria disponível no host."""
    if shutil.which("tegrastats"):
        return "tegrastats"
    if shutil.which("vcgencmd"):
        return "vcgencmd"
    if ler_temperatura_thermal_sysfs() is not None:
        return "thermal_sysfs"
    return "none"


class ColetorTelemetriaHardware:
    """
    Coletor não-bloqueante de telemetria térmica/energética em thread daemon.

    Suporta ``auto``, ``tegrastats`` (Jetson), ``vcgencmd`` (Raspberry Pi),
    ``thermal_sysfs`` (Linux genérico) e ``off``.
    """

    def __init__(self, backend: str = "auto", intervalo_s: float = 1.0) -> None:
        self.backend_solicitado = str(backend).strip().lower()
        self.intervalo_s = max(0.1, float(intervalo_s))
        self.backend = "none"
        self._ativo = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc_tegra: subprocess.Popen[str] | None = None
        self._temps: list[float] = []
        self._potencias: list[float] = []
        self._gpu_usos: list[int] = []
        self._throttled: bool | None = None
        self._amostras = 0
        self._lock = threading.Lock()

    def __enter__(self) -> ColetorTelemetriaHardware:
        self.iniciar()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.parar()

    def iniciar(self) -> None:
        if self.backend_solicitado in {"off", "none", "desativado"}:
            self.backend = "none"
            self._ativo = False
            return

        self.backend = detectar_backend_telemetria() if self.backend_solicitado == "auto" else self.backend_solicitado
        if self.backend == "none":
            self._ativo = False
            return

        self._stop_event.clear()
        self._ativo = True
        alvo = self._loop_tegrastats if self.backend == "tegrastats" else self._loop_polling
        self._thread = threading.Thread(target=alvo, daemon=True)
        self._thread.start()

    def _registrar_amostra(
        self,
        temp_c: float | None = None,
        potencia_w: float | None = None,
        gpu_uso_pct: int | None = None,
        throttled: bool | None = None,
    ) -> None:
        with self._lock:
            self._amostras += 1
            if temp_c is not None:
                self._temps.append(temp_c)
            if potencia_w is not None:
                self._potencias.append(potencia_w)
            if gpu_uso_pct is not None:
                self._gpu_usos.append(gpu_uso_pct)
            if throttled is True:
                self._throttled = True
            elif throttled is False and self._throttled is None:
                self._throttled = False

    def _coletar_uma_vez(self) -> None:
        if self.backend == "vcgencmd":
            temp_c: float | None = None
            throttled: bool | None = None
            try:
                p_temp = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=1.0, check=False)
                if p_temp.returncode == 0:
                    temp_c = parsear_saida_vcgencmd_temp(p_temp.stdout)
                p_thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1.0, check=False)
                if p_thr.returncode == 0:
                    throttled = parsear_throttled_vcgencmd(p_thr.stdout)
            except (OSError, subprocess.SubprocessError):
                pass
            if temp_c is None:
                temp_c = ler_temperatura_thermal_sysfs()
            self._registrar_amostra(temp_c=temp_c, throttled=throttled)
        elif self.backend == "thermal_sysfs":
            temp_c = ler_temperatura_thermal_sysfs()
            if temp_c is not None:
                self._registrar_amostra(temp_c=temp_c)

    def _loop_polling(self) -> None:
        while not self._stop_event.is_set():
            self._coletar_uma_vez()
            if self._stop_event.wait(self.intervalo_s):
                break

    def _loop_tegrastats(self) -> None:
        intervalo_ms = max(100, int(self.intervalo_s * 1000))
        try:
            self._proc_tegra = subprocess.Popen(
                ["tegrastats", "--interval", str(intervalo_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            assert self._proc_tegra.stdout is not None
            for linha in self._proc_tegra.stdout:
                if self._stop_event.is_set():
                    break
                parsed = parsear_linha_tegrastats(linha)
                self._registrar_amostra(
                    temp_c=parsed["temp_c"],
                    potencia_w=parsed["potencia_w"],
                    gpu_uso_pct=parsed["gpu_uso_pct"],
                )
        except OSError:
            pass

    def parar(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._proc_tegra is not None:
            try:
                self._proc_tegra.terminate()
                self._proc_tegra.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError):
                try:
                    self._proc_tegra.kill()
                except OSError:
                    pass
            self._proc_tegra = None

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._ativo and self._amostras == 0 and self.backend in {"vcgencmd", "thermal_sysfs"}:
            self._coletar_uma_vez()

        with self._lock:
            return {
                "backend": self.backend,
                "ativo": self._ativo,
                "intervalo_s": self.intervalo_s,
                "amostras": self._amostras,
                "temp_media_c": round(statistics.mean(self._temps), 2) if self._temps else None,
                "temp_max_c": round(max(self._temps), 2) if self._temps else None,
                "potencia_media_w": round(statistics.mean(self._potencias), 3) if self._potencias else None,
                "potencia_max_w": round(max(self._potencias), 3) if self._potencias else None,
                "gpu_uso_medio_pct": round(statistics.mean(self._gpu_usos), 2) if self._gpu_usos else None,
                "throttled_detectado": self._throttled,
            }
