from __future__ import annotations

import json
import platform
from pathlib import Path


# ============================================================
# MODELOS
# ============================================================

# macOS Apple Silicon / MLX
MODELO_MLX_CALIDAD = "mlx-community/whisper-large-v3-mlx"
MODELO_MLX_RAPIDO = "mlx-community/whisper-large-v3-turbo"

# Windows / Linux / faster-whisper
MODELO_WINDOWS_CALIDAD = "large-v3"
MODELO_WINDOWS_RAPIDO = "large-v3-turbo"


# ============================================================
# MLX WHISPER - macOS Apple Silicon
# ============================================================

def _transcribir_mlx(
    audio_entrada: Path,
    idioma: str,
    modo: str,
) -> tuple[dict, str]:
    import mlx_whisper

    modo = modo.lower().strip()

    modelo = (
        MODELO_MLX_RAPIDO
        if modo == "rapido"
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


# ============================================================
# FASTER-WHISPER - Windows / Linux
# ============================================================

def _transcribir_faster_whisper(
    audio_entrada: Path,
    idioma: str,
    modo: str,
    dispositivo: str,
) -> tuple[dict, str, str]:
    from faster_whisper import WhisperModel

    modo = modo.lower().strip()

    modelo = (
        MODELO_WINDOWS_RAPIDO
        if modo == "rapido"
        else MODELO_WINDOWS_CALIDAD
    )

    dispositivo = dispositivo.lower().strip()

    if dispositivo == "cpu":
        compute_type = "int8"

    elif dispositivo == "cuda":
        compute_type = "int8_float16"

    else:
        raise ValueError(
            f"Dispositivo ASR no soportado: {dispositivo}"
        )

    model = WhisperModel(
        modelo,
        device=dispositivo,
        compute_type=compute_type,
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
                    "start": (
                        float(palabra.start)
                        if palabra.start is not None
                        else None
                    ),
                    "end": (
                        float(palabra.end)
                        if palabra.end is not None
                        else None
                    ),
                    "probability": (
                        float(palabra.probability)
                        if palabra.probability is not None
                        else None
                    ),
                })

        texto = segmento.text.strip()

        if texto:
            texto_completo.append(texto)

        segmentos.append({
            "start": float(segmento.start),
            "end": float(segmento.end),
            "text": texto,
            "words": palabras,
        })

    resultado = {
        "text": " ".join(texto_completo),
        "language": getattr(info, "language", idioma),
        "segments": segmentos,
    }

    modelo_reportado = f"faster-whisper/{modelo}"

    return resultado, modelo_reportado, compute_type


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def transcribir(
    audio_entrada: str | Path,
    carpeta_temp: str | Path = "temp",
    nombre_salida: str = "transcripcion",
    idioma: str = "es",
    modo: str = "calidad",
    dispositivo: str = "cpu",
) -> dict:
    """
    Transcribe un archivo de audio utilizando el backend adecuado.

    macOS Apple Silicon:
        calidad -> MLX Whisper large-v3
        rapido  -> MLX Whisper large-v3-turbo

    Windows / Linux:
        calidad -> faster-whisper large-v3
        rapido  -> faster-whisper large-v3-turbo

    Ambos backends generan una estructura JSON compatible.
    """

    audio_entrada = Path(audio_entrada).expanduser().resolve()
    carpeta_temp = Path(carpeta_temp).expanduser().resolve()

    carpeta_temp.mkdir(parents=True, exist_ok=True)

    if not audio_entrada.exists():
        raise FileNotFoundError(
            f"No existe el archivo de audio: {audio_entrada}"
        )

    modo = modo.lower().strip()

    if modo not in {"calidad", "rapido"}:
        raise ValueError(
            "modo debe ser 'calidad' o 'rapido'. "
            f"Valor recibido: {modo!r}"
        )

    sistema = platform.system()
    arquitectura = platform.machine().lower()

    # --------------------------------------------------------
    # macOS Apple Silicon
    # --------------------------------------------------------

    if sistema == "Darwin" and arquitectura in {"arm64", "aarch64"}:
        resultado, modelo = _transcribir_mlx(
            audio_entrada=audio_entrada,
            idioma=idioma,
            modo=modo,
        )

        backend = "mlx-whisper"
        dispositivo_efectivo = "mlx"
        compute_type = "mlx"

    # --------------------------------------------------------
    # Windows / Linux
    # --------------------------------------------------------

    else:
        resultado, modelo, compute_type = _transcribir_faster_whisper(
            audio_entrada=audio_entrada,
            idioma=idioma,
            modo=modo,
            dispositivo=dispositivo,
        )

        backend = "faster-whisper"
        dispositivo_efectivo = dispositivo.lower().strip()

    # --------------------------------------------------------
    # GUARDAR JSON TEMPORAL
    # --------------------------------------------------------

    ruta_json = carpeta_temp / f"{nombre_salida}.json"

    ruta_json.write_text(
        json.dumps(
            resultado,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # INFORMACIÓN DE EJECUCIÓN
    # --------------------------------------------------------

    print(f"Backend: {backend}")
    print(f"Modelo:  {modelo}")
    print(f"Device:  {dispositivo_efectivo}")
    print(f"Compute: {compute_type}")

    return {
        "json": ruta_json,
        "modelo": modelo,
        "backend": backend,
        "dispositivo": dispositivo_efectivo,
        "compute_type": compute_type,
    }