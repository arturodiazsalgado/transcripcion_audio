from __future__ import annotations

import json
import platform
from pathlib import Path


MODELO_MLX_CALIDAD = "mlx-community/whisper-large-v3-mlx"
MODELO_MLX_RAPIDO = "mlx-community/whisper-large-v3-turbo"
MODELO_WINDOWS = "large-v3"


def _transcribir_mlx(
    audio_entrada: Path,
    idioma: str,
    modo: str,
) -> tuple[dict, str]:
    import mlx_whisper

    modelo = (
        MODELO_MLX_RAPIDO
        if modo.lower() == "rapido"
        else MODELO_MLX_CALIDAD
    )

    resultado = mlx_whisper.transcribe(
        str(audio_entrada),
        path_or_hf_repo=modelo,
        language=idioma,
        word_timestamps=True,
        verbose=False,
    )

    return resultado, modelo


def _transcribir_faster_whisper(
    audio_entrada: Path,
    idioma: str,
) -> tuple[dict, str]:
    from faster_whisper import WhisperModel

    model = WhisperModel(
        MODELO_WINDOWS,
        device="cpu",
        compute_type="int8",
    )

    segments_generator, info = model.transcribe(
        str(audio_entrada),
        language=idioma,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
    )

    segmentos = []
    texto_completo = []

    for segmento in segments_generator:
        palabras = []

        if segmento.words:
            for palabra in segmento.words:
                palabras.append({
                    "word": palabra.word,
                    "start": float(palabra.start)
                    if palabra.start is not None else None,
                    "end": float(palabra.end)
                    if palabra.end is not None else None,
                    "probability": float(palabra.probability)
                    if palabra.probability is not None else None,
                })

        texto = segmento.text.strip()
        texto_completo.append(texto)

        segmentos.append({
            "start": float(segmento.start),
            "end": float(segmento.end),
            "text": texto,
            "words": palabras,
        })

    return {
        "text": " ".join(texto_completo),
        "language": getattr(info, "language", idioma),
        "segments": segmentos,
    }, f"faster-whisper/{MODELO_WINDOWS}"


def transcribir(
    audio_entrada: str | Path,
    carpeta_temp: str | Path = "temp",
    nombre_salida: str = "transcripcion",
    idioma: str = "es",
    modo: str = "calidad",
) -> dict:
    """
    macOS Apple Silicon -> MLX Whisper
    Windows/Linux       -> faster-whisper v0.2

    Los dos backends generan la misma estructura JSON.
    """
    audio_entrada = Path(audio_entrada).expanduser().resolve()
    carpeta_temp = Path(carpeta_temp).expanduser().resolve()
    carpeta_temp.mkdir(parents=True, exist_ok=True)

    sistema = platform.system()
    arquitectura = platform.machine().lower()

    if sistema == "Darwin" and arquitectura in {"arm64", "aarch64"}:
        resultado, modelo = _transcribir_mlx(
            audio_entrada,
            idioma,
            modo,
        )
        backend = "mlx-whisper"
    else:
        resultado, modelo = _transcribir_faster_whisper(
            audio_entrada,
            idioma,
        )
        backend = "faster-whisper"

    ruta_json = carpeta_temp / f"{nombre_salida}.json"
    ruta_json.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Backend: {backend}")
    print(f"Modelo:  {modelo}")

    return {
        "json": ruta_json,
        "modelo": modelo,
        "backend": backend,
    }
