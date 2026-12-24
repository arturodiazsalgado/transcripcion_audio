"""Configura FFmpeg y, opcionalmente, NVIDIA en el proceso actual.

Uso desde Python, antes de cargar pyannote, TorchCodec o faster-whisper:
    from entorno import configurar_entorno
    configurar_entorno()             # CPU o MLX
    configurar_entorno(cuda=True)    # También busca las DLL de NVIDIA

Diagnóstico sin modelos: python entorno.py [--cuda]
En Windows, FFMPEG_SHARED, CUDA_BIN y CUDNN_BIN permiten indicar carpetas
bin absolutas de confianza. No se escribe en el registro ni en el PATH global.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

_WINDOWS = os.name == "nt"

# Windows retira cada directorio al cerrar o perder el objeto que lo registra.
_DLL_HANDLES: dict[Path, object] = {}


def es_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def _buscar(raiz: Path, patron: str) -> list[Path]:
    """Ordena por versión numérica. Por ejemplo, 12.10 precede a 12.9."""

    def version(ruta: Path) -> tuple[int, ...]:
        return tuple(map(int, re.findall(r"\d+", str(ruta.relative_to(raiz)))))

    return sorted(raiz.glob(patron), key=version, reverse=True)


def _carpetas_path() -> list[Path]:
    rutas = []
    for entrada in os.get_exec_path():
        ruta = Path(entrada.strip('"'))
        if ruta.is_absolute():
            rutas.append(ruta)
    return rutas


def _seleccionar(variable: str, candidatas: list[Path], archivos: tuple[str, ...]) -> Path | None:
    indicada = os.environ.get(variable)
    if indicada:
        candidatas = [Path(indicada.strip('"')).expanduser()]

    for ruta in dict.fromkeys(candidatas):
        if not ruta.is_absolute() or not ruta.is_dir():
            continue
        if all(any(f.is_file() for f in ruta.glob(patron)) for patron in archivos):
            return ruta.resolve()

    if indicada:
        raise RuntimeError(
            f"Revisa {variable}={indicada}. Debe ser una carpeta absoluta con "
            + ", ".join(archivos)
        )
    return None


def _ffmpeg_windows() -> Path:
    rutas = _carpetas_path()
    for variable, subruta in (
        ("LOCALAPPDATA", "Microsoft/WinGet/Packages"),
        ("ProgramFiles", "WinGet/Packages"),
    ):
        if os.environ.get(variable):
            paquetes = Path(os.environ[variable]) / subruta
            rutas += _buscar(paquetes, "Gyan.FFmpeg.Shared_*/ffmpeg-*/bin")

    archivos = (
        "ffmpeg.exe",
        "ffprobe.exe",
        "avcodec-*.dll",
        "avformat-*.dll",
        "avutil-*.dll",
        "swresample-*.dll",
    )
    carpeta = _seleccionar("FFMPEG_SHARED", rutas, archivos)
    if carpeta is None:
        raise RuntimeError(
            "No se encontró FFmpeg Shared con ffprobe y las DLL. "
            "Instala Gyan.FFmpeg.Shared o define FFMPEG_SHARED con la ruta a su carpeta bin. "
            "Una instalación estática por sí sola no basta para TorchCodec."
        )
    return carpeta


def _nvidia_windows() -> tuple[Path | None, Path | None]:
    # El backend de este proyecto usa cuBLAS 12 y cuDNN 9 para CUDA 12.
    programas = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    cuda = programas / "NVIDIA GPU Computing Toolkit" / "CUDA"
    cudnn = programas / "NVIDIA" / "CUDNN"
    rutas_cuda = [
        Path(v) / "bin"
        for k, v in os.environ.items()
        if k == "CUDA_PATH" or k.startswith("CUDA_PATH_V12_")
    ]
    rutas_cuda += _buscar(cuda, "v12.*/bin")
    rutas_cudnn = _buscar(cudnn, "v9*/bin/12*/x64") + _buscar(cudnn, "v9*/bin/12*")
    rutas_cudnn += _buscar(cudnn, "v9*/bin")
    for nombre in ("CUDNN_PATH", "CUDNN_HOME"):
        if os.environ.get(nombre):
            raiz = Path(os.environ[nombre])
            rutas_cudnn += _buscar(raiz, "bin/12*/x64") + [raiz / "bin", raiz]
    rutas_path = _carpetas_path()

    # Las variantes para CUDA 12 y 13 comparten el nombre cudnn64_9.dll.
    def es_cuda_13(ruta: Path) -> bool:
        return any(
            re.fullmatch(r"(?:cuda[-_ ]?|v)?13(?:\.\d+)*", parte.lower()) for parte in ruta.parts
        )

    indicada = os.environ.get("CUDNN_BIN")
    if indicada and es_cuda_13(Path(indicada.strip('"'))):
        raise RuntimeError("CUDNN_BIN apunta a CUDA 13. Selecciona cuDNN 9 para CUDA 12.")
    rutas_cudnn = [ruta for ruta in rutas_cudnn + rutas_cuda + rutas_path if not es_cuda_13(ruta)]
    return (
        _seleccionar("CUDA_BIN", rutas_cuda + rutas_path, ("cublas64_12.dll",)),
        _seleccionar("CUDNN_BIN", rutas_cudnn, ("cudnn64_9.dll",)),
    )


def _registrar(*carpetas: Path | None) -> None:
    elegidas = list(dict.fromkeys(p for p in carpetas if p is not None))
    for carpeta in elegidas:
        if carpeta not in _DLL_HANDLES:
            _DLL_HANDLES[carpeta] = os.add_dll_directory(str(carpeta))

    otras = [p for p in os.get_exec_path() if Path(p.strip('"')) not in elegidas]
    os.environ["PATH"] = os.pathsep.join([str(p) for p in elegidas] + otras)


@lru_cache(maxsize=2)
def configurar_entorno(*, cuda: bool = False) -> dict[str, str | None]:
    """Configura una vez por modalidad. CUDA es opcional para CPU y Apple Silicon."""
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
    ffmpeg = cuda_bin = cudnn_bin = None
    if _WINDOWS:
        ffmpeg = _ffmpeg_windows()
        if cuda:
            cuda_bin, cudnn_bin = _nvidia_windows()
        _registrar(ffmpeg, cuda_bin, cudnn_bin)

    info: dict[str, str | None] = {}
    for nombre in ("ffmpeg", "ffprobe"):
        ejecutable = str(ffmpeg / f"{nombre}.exe") if ffmpeg else shutil.which(nombre)
        if ejecutable is None:
            raise RuntimeError(f"No se encontró {nombre}. Instala FFmpeg y revisa el PATH.")
        info[nombre] = ejecutable
    if _WINDOWS and cuda:
        info["CUDA_BIN"] = str(cuda_bin) if cuda_bin else None
        info["CUDNN_BIN"] = str(cudnn_bin) if cudnn_bin else None
    return info


def verificar_cuda_asr() -> None:
    """Comprueba la GPU de faster-whisper independientemente del PyTorch de pyannote."""
    info = configurar_entorno(cuda=True)
    faltantes = [k for k in ("CUDA_BIN", "CUDNN_BIN") if k in info and not info[k]]
    if faltantes:
        raise RuntimeError(
            "Faltan bibliotecas de NVIDIA para faster-whisper (cuBLAS 12 y cuDNN 9 "
            "para CUDA 12). Revisa " + ", ".join(faltantes) + " o usa dispositivo_asr='cpu'."
        )
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            raise RuntimeError("CTranslate2 no detectó GPUs CUDA.")
        if "int8_float16" not in ctranslate2.get_supported_compute_types("cuda"):
            raise RuntimeError("La GPU no admite int8_float16.")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"CUDA no disponible para transcripción. {exc}") from exc


def _diagnosticar(cuda: bool) -> None:
    info = configurar_entorno(cuda=cuda)
    print(f"Python {sys.version.split()[0]} en {sys.platform}")
    for clave, valor in info.items():
        print(f"{clave}: {valor or 'no encontrado'}")
    for clave in ("ffmpeg", "ffprobe"):
        ejecutable = info[clave]
        assert ejecutable is not None
        proceso = subprocess.run(
            [ejecutable, "-version"],
            check=True,
            timeout=10,
            capture_output=True,
            text=True,
            errors="replace",
        )
        print(proceso.stdout.splitlines()[0])

    # Abrir un WAV real fuerza la carga de las bibliotecas nativas de TorchCodec.
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "prueba.wav"
        with wave.open(str(ruta), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            audio.writeframes(bytes(8000))
        try:
            from torchcodec.decoders import AudioDecoder

            muestras = AudioDecoder(str(ruta)).get_all_samples()
            if muestras.data.numel() != 4000:
                raise RuntimeError("Cantidad inesperada de muestras.")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Falta {exc.name}. Activa el entorno virtual e instala las dependencias "
                "de requirements/ correspondientes a tu plataforma."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Falló la lectura con TorchCodec. Revisa las bibliotecas compartidas de "
                f"FFmpeg y la compatibilidad entre torch y torchcodec. {exc}"
            ) from exc
    print("TorchCodec: OK (WAV mono de 16 kHz)")
    if cuda:
        verificar_cuda_asr()
        print("CTranslate2: GPU visible con int8_float16. No se ejecutó Whisper.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verifica el entorno sin descargar modelos.")
    parser.add_argument("--cuda", action="store_true", help="Verifica también CUDA para ASR.")
    try:
        _diagnosticar(parser.parse_args().cuda)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Error: {error}")
