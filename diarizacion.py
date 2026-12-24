from __future__ import annotations

import json
from pathlib import Path

from entorno import configurar_entorno

MODELO_DIARIZACION = "pyannote/speaker-diarization-community-1"


def _convertir_anotacion(anotacion, speaker_prefix: str) -> list[dict]:
    resultados = []

    if hasattr(anotacion, "itertracks"):
        iterator = (
            (segmento, speaker) for segmento, _, speaker in anotacion.itertracks(yield_label=True)
        )
    else:
        iterator = anotacion

    for segmento, speaker in iterator:
        resultados.append(
            {
                "start": float(segmento.start),
                "end": float(segmento.end),
                "speaker": f"{speaker_prefix}{speaker}",
            }
        )

    return resultados


def diarizar(
    audio_entrada: str | Path,
    carpeta_temp: str | Path = "temp",
    nombre_salida: str = "diarizacion",
    speaker_prefix: str = "",
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    num_speakers: int | None = None,
    token: str | None = None,
    dispositivo: str = "cpu",
) -> dict:
    """
    Identifica voces distintas sin inferir identidad ni rol.
    """
    audio_entrada = Path(audio_entrada).expanduser().resolve()
    carpeta_temp = Path(carpeta_temp).expanduser().resolve()
    carpeta_temp.mkdir(parents=True, exist_ok=True)

    if not audio_entrada.exists():
        raise FileNotFoundError(f"No existe el audio: {audio_entrada}")

    if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
        raise ValueError("Usa num_speakers o min_speakers/max_speakers, no ambos.")

    dispositivo = dispositivo.lower().strip()

    if dispositivo not in {"cpu", "cuda"}:
        raise ValueError(f"Dispositivo de diarización no soportado: {dispositivo}")

    configurar_entorno()  # PyTorch gestiona sus propias bibliotecas CUDA.
    import torch
    from pyannote.audio import Pipeline

    if dispositivo == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Se solicitó CUDA para diarización, pero PyTorch no detecta una GPU CUDA."
            )

    print(f"Cargando {MODELO_DIARIZACION}...")
    pipeline = Pipeline.from_pretrained(MODELO_DIARIZACION, **({"token": token} if token else {}))
    if pipeline is None:
        raise RuntimeError("Revisa el acceso a Community-1 y la sesión de Hugging Face.")
    pipeline.to(torch.device(dispositivo))

    parametros = {}
    if num_speakers is not None:
        parametros["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            parametros["min_speakers"] = min_speakers
        if max_speakers is not None:
            parametros["max_speakers"] = max_speakers

    output = pipeline(str(audio_entrada), **parametros)

    normal = _convertir_anotacion(output.speaker_diarization, speaker_prefix)

    exclusiva_obj = getattr(output, "exclusive_speaker_diarization", output.speaker_diarization)
    exclusiva = _convertir_anotacion(exclusiva_obj, speaker_prefix)

    ruta_normal = carpeta_temp / f"{nombre_salida}.json"
    ruta_exclusiva = carpeta_temp / f"{nombre_salida}_exclusiva.json"

    ruta_normal.write_text(json.dumps(normal, ensure_ascii=False, indent=2), encoding="utf-8")
    ruta_exclusiva.write_text(
        json.dumps(exclusiva, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    speakers = sorted({x["speaker"] for x in exclusiva})
    print(f"Hablantes detectados: {len(speakers)} -> {', '.join(speakers)}")

    return {
        "json": ruta_normal,
        "json_exclusiva": ruta_exclusiva,
        "modelo": MODELO_DIARIZACION,
        "speakers": speakers,
        "dispositivo": dispositivo,
    }
