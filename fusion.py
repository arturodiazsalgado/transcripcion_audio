from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def _formato_tiempo(segundos: float) -> str:
    horas = int(segundos // 3600)
    minutos = int((segundos % 3600) // 60)
    segundos = int(segundos % 60)
    return f"{horas:02d}:{minutos:02d}:{segundos:02d}"


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _speaker_segmento(
    inicio: float,
    fin: float,
    diarizacion: list[dict],
) -> tuple[str, float]:
    puntuacion = defaultdict(float)

    for turno in diarizacion:
        solape = _overlap(
            inicio,
            fin,
            turno["start"],
            turno["end"],
        )
        if solape > 0:
            puntuacion[turno["speaker"]] += solape

    if puntuacion:
        total = sum(puntuacion.values())
        speaker = max(puntuacion, key=puntuacion.get)
        return speaker, puntuacion[speaker] / total if total else 0.0

    centro = (inicio + fin) / 2
    turno = min(
        diarizacion,
        key=lambda x: min(
            abs(centro - x["start"]),
            abs(centro - x["end"]),
        ),
    )
    return turno["speaker"], 0.0


def _fusionar_una_rama(
    transcripcion_json: Path,
    diarizacion_json: Path,
    label: str,
    duracion_isla: float = 6.0,
    gap_isla: float = 1.5,
    gap_agrupar: float = 2.0,
) -> list[dict]:
    whisper = json.loads(
        transcripcion_json.read_text(encoding="utf-8")
    )
    diarizacion = json.loads(
        diarizacion_json.read_text(encoding="utf-8")
    )

    if not diarizacion:
        return []

    segmentos = []

    for segmento in whisper.get("segments", []):
        inicio = float(segmento["start"])
        fin = float(segmento["end"])
        texto = segmento.get("text", "").strip()

        if not texto:
            continue

        speaker, confianza = _speaker_segmento(
            inicio,
            fin,
            diarizacion,
        )

        segmentos.append({
            "start": inicio,
            "end": fin,
            "speaker": speaker,
            "audio_side": label,
            "speaker_overlap_confidence": round(confianza, 4),
            "text": texto,
        })

    # Suavizado dentro de la misma rama.
    for i in range(1, len(segmentos) - 1):
        anterior = segmentos[i - 1]
        actual = segmentos[i]
        siguiente = segmentos[i + 1]

        duracion = actual["end"] - actual["start"]
        gap_antes = actual["start"] - anterior["end"]
        gap_despues = siguiente["start"] - actual["end"]

        if (
            anterior["speaker"] == siguiente["speaker"]
            and actual["speaker"] != anterior["speaker"]
            and duracion <= duracion_isla
            and gap_antes <= gap_isla
            and gap_despues <= gap_isla
        ):
            actual["speaker"] = anterior["speaker"]

    intervenciones = []

    for segmento in segmentos:
        if not intervenciones:
            intervenciones.append(segmento.copy())
            continue

        anterior = intervenciones[-1]
        gap = segmento["start"] - anterior["end"]

        if (
            segmento["speaker"] == anterior["speaker"]
            and gap <= gap_agrupar
        ):
            anterior["end"] = segmento["end"]
            anterior["text"] += " " + segmento["text"]
            anterior["speaker_overlap_confidence"] = round(
                min(
                    anterior["speaker_overlap_confidence"],
                    segmento["speaker_overlap_confidence"],
                ),
                4,
            )
        else:
            intervenciones.append(segmento.copy())

    return intervenciones


def _nombre_seguro(valor: str) -> str:
    valor = re.sub(r"\s+", "_", valor.strip())
    valor = re.sub(
        r"[^A-Za-z0-9ÁÉÍÓÚÜÑáéíóúüñ_-]+",
        "",
        valor,
    )
    return valor or "sin_identificador"


def _crear_nombre_base(
    ejecutivo: str,
    cliente_esperado: str,
    archivo_origen: Path,
) -> str:
    return "__".join([
        _nombre_seguro(ejecutivo),
        _nombre_seguro(cliente_esperado),
        _nombre_seguro(archivo_origen.stem),
    ])


def fusionar_ramas(
    ramas: list[dict],
    archivo_origen: str | Path,
    metadata_audio: dict,
    estrategia_audio: str,
    ejecutivo: str,
    cliente_esperado: str,
    terceros_posibles: bool,
    idioma: str,
    carpeta_salida: str | Path = "output",
) -> dict:
    """
    Fusiona una rama mono o múltiples ramas de canal.

    Cuando existen dos canales, cada rama se fusiona por separado y
    finalmente las intervenciones se ordenan por timestamp. Esto conserva
    solapamientos reales entre ambos lados de la llamada.
    """
    archivo_origen = Path(archivo_origen)
    carpeta_salida = Path(carpeta_salida).resolve()
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    todas = []
    modelos_asr = []
    modelos_diar = []
    backends = []

    for rama in ramas:
        intervenciones = _fusionar_una_rama(
            Path(rama["transcripcion_json"]),
            Path(rama["diarizacion_json"]),
            rama["label"],
        )
        todas.extend(intervenciones)
        modelos_asr.append(rama["modelo_transcripcion"])
        modelos_diar.append(rama["modelo_diarizacion"])
        backends.append(rama["backend_transcripcion"])

    # No agrupamos entre canales: sólo ordenamos cronológicamente.
    todas.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))

    speakers = sorted({x["speaker"] for x in todas})

    nombre_base = _crear_nombre_base(
        ejecutivo,
        cliente_esperado,
        archivo_origen,
    )

    ruta_txt = carpeta_salida / f"{nombre_base}.txt"
    ruta_json = carpeta_salida / f"{nombre_base}.json"

    with ruta_txt.open("w", encoding="utf-8") as f:
        for item in todas:
            inicio = _formato_tiempo(item["start"])
            fin = _formato_tiempo(item["end"])
            f.write(
                f"[{inicio} --> {fin}] {item['speaker']}:\n"
                f"{item['text']}\n\n"
            )

    salida_json = {
        "schema_version": "1.1",
        "call": {
            "source_file": archivo_origen.name,
            "output_id": nombre_base,
            "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            "audio": metadata_audio,
            "audio_strategy": estrategia_audio,
        },
        "participants": {
            "agent": {
                "identifier": ejecutivo,
                "status": "confirmed",
                "speaker_id": None,
            },
            "expected_client": {
                "identifier": cliente_esperado,
                "status": "expected_not_verified",
                "speaker_id": None,
            },
            "third_parties": {
                "possible": bool(terceros_posibles),
                "identified": [],
            },
        },
        "identity_constraints": {
            "speaker_ids_are_acoustic_clusters_only": True,
            "audio_side_does_not_imply_identity": True,
            "agent_speaker_not_assigned": True,
            "expected_client_presence_not_verified": True,
        },
        "processing": {
            "language": idioma,
            "detected_speaker_count": len(speakers),
            "transcription_models": sorted(set(modelos_asr)),
            "transcription_backends": sorted(set(backends)),
            "diarization_models": sorted(set(modelos_diar)),
            "branches_processed": [
                {
                    "label": r["label"],
                    "audio": r["audio"],
                }
                for r in ramas
            ],
        },
        "detected_speakers": [
            {
                "speaker_id": speaker,
                "audio_side": next(
                    (
                        x["audio_side"]
                        for x in todas
                        if x["speaker"] == speaker
                    ),
                    None,
                ),
                "assigned_role": None,
                "assigned_identifier": None,
            }
            for speaker in speakers
        ],
        "segments": todas,
    }

    ruta_json.write_text(
        json.dumps(
            salida_json,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "txt": ruta_txt,
        "json": ruta_json,
        "nombre_base": nombre_base,
    }
