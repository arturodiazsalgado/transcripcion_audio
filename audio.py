from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path


def _ejecutar(comando: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        comando,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _comprobar_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("No se encontró FFmpeg en PATH.")
    if shutil.which("ffprobe") is None:
        raise RuntimeError("No se encontró ffprobe en PATH.")


def inspeccionar_audio(archivo: str | Path) -> dict:
    _comprobar_ffmpeg()
    archivo = Path(archivo).expanduser().resolve()

    if not archivo.exists():
        raise FileNotFoundError(f"No existe el archivo: {archivo}")

    comando = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,channel_layout,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(archivo),
    ]

    resultado = _ejecutar(comando)
    datos = json.loads(resultado.stdout or "{}")
    streams = datos.get("streams", [])
    stream = streams[0] if streams else {}
    formato = datos.get("format", {})
    duracion = stream.get("duration") or formato.get("duration")

    return {
        "source_file": archivo.name,
        "source_path": str(archivo),
        "codec": stream.get("codec_name"),
        "sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "channels": int(stream["channels"]) if stream.get("channels") else None,
        "channel_layout": stream.get("channel_layout"),
        "duration_seconds": float(duracion) if duracion else None,
    }


def _crear_wav_estereo_16k(
    archivo_entrada: Path,
    salida: Path,
) -> None:
    comando = [
        "ffmpeg",
        "-y",
        "-i", str(archivo_entrada),
        "-vn",
        "-ac", "2",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(salida),
    ]
    subprocess.run(comando, check=True)


def _crear_wav_mono(
    archivo_entrada: Path,
    salida: Path,
) -> None:
    comando = [
        "ffmpeg",
        "-y",
        "-i", str(archivo_entrada),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(salida),
    ]
    subprocess.run(comando, check=True)


def _separar_canales(
    wav_estereo: Path,
    canal_a: Path,
    canal_b: Path,
) -> None:
    comando = [
        "ffmpeg",
        "-y",
        "-i", str(wav_estereo),
        "-filter_complex",
        "[0:a]channelsplit=channel_layout=stereo[left][right]",
        "-map", "[left]",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(canal_a),
        "-map", "[right]",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(canal_b),
    ]
    subprocess.run(comando, check=True)


def _correlacion_canales_pcm16(wav_estereo: Path) -> dict:
    """
    Calcula correlación de Pearson y energía RMS de ambos canales
    sin cargar el archivo completo en memoria.
    """
    with wave.open(str(wav_estereo), "rb") as w:
        if w.getnchannels() != 2:
            raise ValueError("El archivo de análisis debe ser estéreo.")
        if w.getsampwidth() != 2:
            raise ValueError("Se esperaba PCM 16-bit.")

        n = 0
        sum_x = sum_y = 0.0
        sum_x2 = sum_y2 = 0.0
        sum_xy = 0.0

        while True:
            frames = w.readframes(8192)
            if not frames:
                break

            # PCM16 little-endian intercalado L,R.
            import array
            samples = array.array("h")
            samples.frombytes(frames)

            # wave/FFmpeg generan little-endian en las plataformas objetivo.
            xs = samples[0::2]
            ys = samples[1::2]

            for x, y in zip(xs, ys):
                xf = float(x)
                yf = float(y)
                n += 1
                sum_x += xf
                sum_y += yf
                sum_x2 += xf * xf
                sum_y2 += yf * yf
                sum_xy += xf * yf

    if n == 0:
        return {
            "correlation": 0.0,
            "rms_a": 0.0,
            "rms_b": 0.0,
        }

    mean_x = sum_x / n
    mean_y = sum_y / n

    var_x = max(0.0, (sum_x2 / n) - (mean_x * mean_x))
    var_y = max(0.0, (sum_y2 / n) - (mean_y * mean_y))
    cov = (sum_xy / n) - (mean_x * mean_y)

    denom = math.sqrt(var_x * var_y)
    corr = cov / denom if denom > 0 else 0.0

    rms_a = math.sqrt(sum_x2 / n)
    rms_b = math.sqrt(sum_y2 / n)

    return {
        "correlation": round(corr, 6),
        "rms_a": round(rms_a, 2),
        "rms_b": round(rms_b, 2),
    }


def preparar_audio(
    archivo_entrada: str | Path,
    carpeta_temp: str | Path = "temp",
    modo_canales: str = "auto",
    umbral_correlacion_duplicado: float = 0.95,
) -> dict:
    """
    Decide entre:
      - strategy='mono'
      - strategy='per_channel'

    AUTO:
      * 1 canal -> mono
      * 2 canales muy correlacionados -> downmix a mono
      * 2 canales diferenciados -> procesamiento independiente por canal

    La correlación es una heurística. El modo puede forzarse desde main.py.
    """
    _comprobar_ffmpeg()

    archivo_entrada = Path(archivo_entrada).expanduser().resolve()
    carpeta_temp = Path(carpeta_temp).expanduser().resolve()

    if not archivo_entrada.exists():
        raise FileNotFoundError(f"No existe el archivo de entrada: {archivo_entrada}")

    carpeta_temp.mkdir(parents=True, exist_ok=True)
    metadata = inspeccionar_audio(archivo_entrada)

    canales = metadata.get("channels")
    if not canales:
        raise RuntimeError("No se pudo detectar ningún stream de audio.")

    modo = modo_canales.lower().strip()
    if modo not in {"auto", "mono", "separados"}:
        raise ValueError("MODO_CANALES debe ser: auto, mono o separados.")

    mono = carpeta_temp / "audio_normalizado.wav"

    # Mono original o usuario fuerza downmix.
    if canales == 1 or modo == "mono":
        _crear_wav_mono(archivo_entrada, mono)

        metadata["channel_analysis"] = {
            "original_channels": canales,
            "mode_requested": modo,
            "strategy": "mono",
            "reason": "single_channel" if canales == 1 else "forced_mono",
        }

        return {
            "strategy": "mono",
            "audio_files": [mono],
            "metadata": metadata,
        }

    # Para v0.2 tratamos específicamente archivos estéreo.
    if canales != 2:
        # Más de 2 canales: de momento hacemos un downmix seguro.
        _crear_wav_mono(archivo_entrada, mono)

        metadata["channel_analysis"] = {
            "original_channels": canales,
            "mode_requested": modo,
            "strategy": "mono",
            "reason": "more_than_two_channels_fallback",
        }

        return {
            "strategy": "mono",
            "audio_files": [mono],
            "metadata": metadata,
        }

    wav_estereo = carpeta_temp / "audio_estereo_analisis.wav"
    canal_a = carpeta_temp / "side_a.wav"
    canal_b = carpeta_temp / "side_b.wav"

    _crear_wav_estereo_16k(archivo_entrada, wav_estereo)
    metricas = _correlacion_canales_pcm16(wav_estereo)

    print(
        "Análisis de canales: "
        f"correlación={metricas['correlation']:.3f}, "
        f"RMS A={metricas['rms_a']:.1f}, "
        f"RMS B={metricas['rms_b']:.1f}"
    )

    if modo == "separados":
        usar_separados = True
        reason = "forced_per_channel"
    else:
        usar_separados = (
            abs(metricas["correlation"]) < umbral_correlacion_duplicado
        )
        reason = (
            "channels_differentiated"
            if usar_separados
            else "channels_highly_correlated"
        )

    if usar_separados:
        _separar_canales(wav_estereo, canal_a, canal_b)

        metadata["channel_analysis"] = {
            "original_channels": 2,
            "mode_requested": modo,
            "correlation": metricas["correlation"],
            "rms_a": metricas["rms_a"],
            "rms_b": metricas["rms_b"],
            "duplicate_threshold": umbral_correlacion_duplicado,
            "strategy": "per_channel",
            "reason": reason,
        }

        return {
            "strategy": "per_channel",
            "audio_files": [canal_a, canal_b],
            "metadata": metadata,
        }

    _crear_wav_mono(archivo_entrada, mono)

    metadata["channel_analysis"] = {
        "original_channels": 2,
        "mode_requested": modo,
        "correlation": metricas["correlation"],
        "rms_a": metricas["rms_a"],
        "rms_b": metricas["rms_b"],
        "duplicate_threshold": umbral_correlacion_duplicado,
        "strategy": "mono",
        "reason": reason,
    }

    return {
        "strategy": "mono",
        "audio_files": [mono],
        "metadata": metadata,
    }
