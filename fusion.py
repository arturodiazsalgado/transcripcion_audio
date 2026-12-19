from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# UTILIDADES
# ============================================================

def formato_tiempo(segundos: float) -> str:
    """Convierte segundos a HH:MM:SS para la salida TXT."""
    segundos = max(0.0, float(segundos))
    horas = int(segundos // 3600)
    minutos = int((segundos % 3600) // 60)
    segundos_enteros = int(segundos % 60)
    return f"{horas:02d}:{minutos:02d}:{segundos_enteros:02d}"


def overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    """Duración del solapamiento entre dos intervalos."""
    return max(0.0, min(float(a2), float(b2)) - max(float(a1), float(b1)))


def _normalizar_texto(texto: str) -> str:
    """Limpia espacios sin alterar el contenido lingüístico."""
    texto = re.sub(r"\s+", " ", texto).strip()
    texto = re.sub(r"\s+([,.;:!?%…)\]}>»])", r"\1", texto)
    texto = re.sub(r"([¿¡(\[<{«])\s+", r"\1", texto)
    return texto


def _unir_palabras(tokens: list[str]) -> str:
    """Reconstruye texto a partir de tokens/palabras de Whisper."""
    if not tokens:
        return ""

    texto = ""

    for token in tokens:
        if token is None:
            continue

        token = str(token)
        if not token:
            continue

        if not texto:
            texto = token.lstrip()
            continue

        # faster-whisper suele incluir un espacio inicial en word.
        if token[:1].isspace():
            texto += token
            continue

        # Puntuación de cierre: no insertar espacio.
        if token[0] in ",.;:!?%…)]}>»":
            texto += token
            continue

        # Signos de apertura: no insertar espacio después.
        if texto.endswith(("¿", "¡", "(", "[", "{", "<", "«")):
            texto += token
            continue

        texto += " " + token

    return _normalizar_texto(texto)


def _cargar_json(ruta: str | Path) -> Any:
    ruta = Path(ruta).expanduser().resolve()
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo JSON: {ruta}")
    return json.loads(ruta.read_text(encoding="utf-8"))


# ============================================================
# ASIGNACIÓN TEMPORAL DE SPEAKER
# ============================================================

def speaker_intervalo(
    inicio: float,
    fin: float,
    diarizacion: list[dict],
) -> tuple[str, float, str]:
    """
    Asigna un intervalo al speaker con mayor solapamiento.

    Devuelve: speaker, confianza temporal [0,1], método.
    Si no hay solapamiento, usa el speaker más cercano y confianza 0.
    """
    if not diarizacion:
        return "UNKNOWN", 0.0, "no_diarization"

    inicio = float(inicio)
    fin = float(fin)
    if fin < inicio:
        inicio, fin = fin, inicio

    puntuacion: dict[str, float] = defaultdict(float)

    for turno in diarizacion:
        solape = overlap(inicio, fin, turno["start"], turno["end"])
        if solape > 0:
            puntuacion[str(turno["speaker"])] += solape

    if puntuacion:
        total = sum(puntuacion.values())
        speaker = max(puntuacion, key=puntuacion.get)
        confianza = puntuacion[speaker] / total if total > 0 else 0.0
        return speaker, float(confianza), "overlap"

    # Fallback: speaker más cercano al centro del intervalo.
    centro = (inicio + fin) / 2.0

    def distancia(turno: dict) -> float:
        t0 = float(turno["start"])
        t1 = float(turno["end"])
        if t0 <= centro <= t1:
            return 0.0
        return min(abs(centro - t0), abs(centro - t1))

    turno_cercano = min(diarizacion, key=distancia)
    return str(turno_cercano["speaker"]), 0.0, "nearest"


# ============================================================
# WORD-LEVEL ALIGNMENT
# ============================================================

def alinear_palabras(
    whisper: dict,
    diarizacion: list[dict],
    audio_side: str,
) -> tuple[list[dict], dict]:
    """
    Alinea cada palabra de Whisper con la diarización exclusiva.

    Si un segmento no contiene words/timestamps utilizables,
    aplica fallback al segmento completo para mantener compatibilidad.
    """
    unidades: list[dict] = []

    estadisticas = {
        "word_units": 0,
        "segment_fallback_units": 0,
        "overlap_assignments": 0,
        "nearest_assignments": 0,
        "unknown_assignments": 0,
    }

    for segmento in whisper.get("segments", []):
        palabras = segmento.get("words") or []
        palabras_validas = []

        for palabra in palabras:
            inicio = palabra.get("start")
            fin = palabra.get("end")
            texto = palabra.get("word", palabra.get("text", ""))

            if (
                inicio is None
                or fin is None
                or texto is None
                or str(texto) == ""
            ):
                continue

            palabras_validas.append(
                {
                    "start": float(inicio),
                    "end": float(fin),
                    "text": str(texto),
                    "asr_probability": palabra.get("probability"),
                }
            )

        # Camino principal: word-level.
        if palabras_validas:
            for palabra in palabras_validas:
                speaker, confianza, metodo = speaker_intervalo(
                    palabra["start"],
                    palabra["end"],
                    diarizacion,
                )

                unidades.append(
                    {
                        "start": palabra["start"],
                        "end": palabra["end"],
                        "speaker": speaker,
                        "audio_side": audio_side,
                        "confidence": confianza,
                        "alignment_method": f"word_{metodo}",
                        "text": palabra["text"],
                        "asr_probability": palabra["asr_probability"],
                    }
                )

                estadisticas["word_units"] += 1
                if metodo == "overlap":
                    estadisticas["overlap_assignments"] += 1
                elif metodo == "nearest":
                    estadisticas["nearest_assignments"] += 1
                else:
                    estadisticas["unknown_assignments"] += 1

            continue

        # Fallback: segmento completo.
        texto_segmento = str(segmento.get("text", "")).strip()
        inicio_segmento = segmento.get("start")
        fin_segmento = segmento.get("end")

        if (
            not texto_segmento
            or inicio_segmento is None
            or fin_segmento is None
        ):
            continue

        speaker, confianza, metodo = speaker_intervalo(
            float(inicio_segmento),
            float(fin_segmento),
            diarizacion,
        )

        unidades.append(
            {
                "start": float(inicio_segmento),
                "end": float(fin_segmento),
                "speaker": speaker,
                "audio_side": audio_side,
                "confidence": confianza,
                "alignment_method": f"segment_{metodo}",
                "text": texto_segmento,
                "asr_probability": None,
            }
        )

        estadisticas["segment_fallback_units"] += 1
        if metodo == "overlap":
            estadisticas["overlap_assignments"] += 1
        elif metodo == "nearest":
            estadisticas["nearest_assignments"] += 1
        else:
            estadisticas["unknown_assignments"] += 1

    return unidades, estadisticas


# ============================================================
# AGRUPACIÓN EN INTERVENCIONES
# ============================================================

def agrupar_intervenciones(
    unidades: list[dict],
    gap_agrupar: float = 1.5,
) -> list[dict]:
    """
    Reagrupa palabras/unidades consecutivas del mismo speaker.

    Un cambio de speaker SIEMPRE corta la intervención.
    No se aplica el antiguo suavizado de "islas".
    """
    if not unidades:
        return []

    unidades = sorted(
        unidades,
        key=lambda x: (float(x["start"]), float(x["end"])),
    )

    intervenciones: list[dict] = []

    def nueva_intervencion(unidad: dict) -> dict:
        duracion = max(
            float(unidad["end"]) - float(unidad["start"]),
            0.001,
        )
        return {
            "start": float(unidad["start"]),
            "end": float(unidad["end"]),
            "speaker": unidad["speaker"],
            "audio_side": unidad["audio_side"],
            "_tokens": [unidad["text"]],
            "_confidence_weighted_sum": float(unidad["confidence"]) * duracion,
            "_duration_sum": duracion,
            "_alignment_methods": {unidad["alignment_method"]},
        }

    for unidad in unidades:
        if not intervenciones:
            intervenciones.append(nueva_intervencion(unidad))
            continue

        actual = intervenciones[-1]
        gap = float(unidad["start"]) - float(actual["end"])

        mismo_speaker = unidad["speaker"] == actual["speaker"]
        mismo_lado = unidad["audio_side"] == actual["audio_side"]

        if mismo_speaker and mismo_lado and gap <= gap_agrupar:
            actual["end"] = max(float(actual["end"]), float(unidad["end"]))
            actual["_tokens"].append(unidad["text"])

            duracion = max(
                float(unidad["end"]) - float(unidad["start"]),
                0.001,
            )
            actual["_confidence_weighted_sum"] += (
                float(unidad["confidence"]) * duracion
            )
            actual["_duration_sum"] += duracion
            actual["_alignment_methods"].add(unidad["alignment_method"])
        else:
            intervenciones.append(nueva_intervencion(unidad))

    salida: list[dict] = []

    for item in intervenciones:
        duracion_total = max(float(item["_duration_sum"]), 0.001)
        confianza = (
            float(item["_confidence_weighted_sum"]) / duracion_total
        )

        metodos = sorted(item["_alignment_methods"])
        metodo_final = (
            "word_level"
            if metodos == ["word_overlap"]
            else "+".join(metodos)
        )

        salida.append(
            {
                "start": round(float(item["start"]), 4),
                "end": round(float(item["end"]), 4),
                "speaker": item["speaker"],
                "audio_side": item["audio_side"],
                "speaker_overlap_confidence": round(
                    min(max(confianza, 0.0), 1.0),
                    4,
                ),
                "alignment_method": metodo_final,
                "text": _unir_palabras(item["_tokens"]),
            }
        )

    return salida


# ============================================================
# PROCESAR UNA RAMA
# ============================================================

def fusionar_rama(
    rama: dict,
    gap_agrupar: float = 1.5,
) -> tuple[list[dict], list[dict], dict]:
    """Fusiona una rama de audio (MONO, SIDE_A o SIDE_B)."""
    whisper = _cargar_json(rama["transcripcion_json"])
    diarizacion = _cargar_json(rama["diarizacion_json"])

    audio_side = str(rama.get("label", "MONO"))

    unidades, estadisticas = alinear_palabras(
        whisper=whisper,
        diarizacion=diarizacion,
        audio_side=audio_side,
    )

    intervenciones = agrupar_intervenciones(
        unidades=unidades,
        gap_agrupar=gap_agrupar,
    )

    speakers_ids = sorted(
        {
            str(turno["speaker"])
            for turno in diarizacion
            if turno.get("speaker") is not None
        }
    )

    speakers = [
        {
            "speaker_id": speaker_id,
            "audio_side": audio_side,
        }
        for speaker_id in speakers_ids
    ]

    estadisticas.update(
        {
            "branch": audio_side,
            "detected_speaker_count": len(speakers_ids),
            "detected_speakers": speakers_ids,
        }
    )

    return intervenciones, speakers, estadisticas


# ============================================================
# SALIDA FINAL MULTIRRAMA
# ============================================================

def fusionar_ramas(
    *,
    ramas: list[dict],
    archivo_origen: str | Path,
    metadata_audio: dict,
    estrategia_audio: str,
    idioma: str,
    nombre_ejecutivo: str | None = None,
    nombre_cliente: str | None = None,
    terceros_posibles: bool = True,
    carpeta_salida: str | Path = "output",
    gap_agrupar: float = 1.5,
) -> dict[str, Path]:
    """
    Fusiona transcripción + diarización para todas las ramas.

    La asignación de speaker se realiza a nivel de PALABRA cuando
    Whisper entrega timestamps por palabra. La identidad real de los
    speakers no se infiere aquí: siguen siendo clusters acústicos.
    """
    if not ramas:
        raise ValueError("No hay ramas para fusionar.")

    archivo_origen = Path(archivo_origen).expanduser().resolve()
    carpeta_salida = Path(carpeta_salida).expanduser().resolve()
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    # Metadata externa: no se usa para identificar SPEAKER_XX.
    if isinstance(nombre_ejecutivo, str):
        nombre_ejecutivo = nombre_ejecutivo.strip() or None

    if isinstance(nombre_cliente, str):
        nombre_cliente = nombre_cliente.strip() or None

    todas_intervenciones: list[dict] = []
    todos_speakers: list[dict] = []
    alignment_por_rama: list[dict] = []

    for rama in ramas:
        intervenciones, speakers, estadisticas = fusionar_rama(
            rama=rama,
            gap_agrupar=gap_agrupar,
        )
        todas_intervenciones.extend(intervenciones)
        todos_speakers.extend(speakers)
        alignment_por_rama.append(estadisticas)

    todas_intervenciones.sort(
        key=lambda x: (
            float(x["start"]),
            str(x["audio_side"]),
            str(x["speaker"]),
        )
    )

    # Evitar duplicados en metadata de speakers.
    speakers_unicos = []
    vistos = set()
    for speaker in todos_speakers:
        clave = (speaker["speaker_id"], speaker["audio_side"])
        if clave in vistos:
            continue
        vistos.add(clave)
        speakers_unicos.append(speaker)

    modelos_transcripcion = list(
        dict.fromkeys(
            str(rama.get("modelo_transcripcion", ""))
            for rama in ramas
            if rama.get("modelo_transcripcion")
        )
    )

    backends_transcripcion = list(
        dict.fromkeys(
            str(rama.get("backend_transcripcion", ""))
            for rama in ramas
            if rama.get("backend_transcripcion")
        )
    )

    modelos_diarizacion = list(
        dict.fromkeys(
            str(rama.get("modelo_diarizacion", ""))
            for rama in ramas
            if rama.get("modelo_diarizacion")
        )
    )

    # main_function.py renombra luego estos archivos al experiment_id.
    # Los nombres de personas no se incluyen en filenames.
    nombre_base = archivo_origen.stem
    ruta_txt = carpeta_salida / f"{nombre_base}.txt"
    ruta_json = carpeta_salida / f"{nombre_base}.json"

    datos = {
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
                "name": nombre_ejecutivo,
            },
            "expected_client": {
                "name": nombre_cliente,
            },
            "third_parties": {
                "possible": bool(terceros_posibles),
            },
        },
        "identity_constraints": {
            "speaker_ids_are_acoustic_clusters_only": True,
            "audio_side_does_not_imply_identity": True,
            "participant_names_are_metadata_only": True,
            "speaker_identity_assignment_performed": False,
        },
        "processing": {
            "language": idioma,
            # Fuente de verdad: pyannote, no las intervenciones finales.
            "detected_speaker_count": len(
                {
                    (s["speaker_id"], s["audio_side"])
                    for s in speakers_unicos
                }
            ),
            "transcription_models": modelos_transcripcion,
            "transcription_backends": backends_transcripcion,
            "diarization_models": modelos_diarizacion,
            "branches_processed": [
                {
                    "label": rama.get("label"),
                    "audio": str(rama.get("audio", "")),
                }
                for rama in ramas
            ],
            "speaker_alignment": {
                "method": "word_level",
                "fallback": "segment_level_when_words_unavailable",
                "nearest_speaker_fallback": True,
                "gap_group_seconds": float(gap_agrupar),
                "branches": alignment_por_rama,
            },
        },
        "detected_speakers": speakers_unicos,
        "segments": todas_intervenciones,
    }

    ruta_json.write_text(
        json.dumps(datos, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with ruta_txt.open("w", encoding="utf-8") as archivo_txt:
        for item in todas_intervenciones:
            inicio = formato_tiempo(item["start"])
            fin = formato_tiempo(item["end"])
            archivo_txt.write(
                f"[{inicio} --> {fin}] {item['speaker']}:\n"
            )
            archivo_txt.write(item["text"].strip() + "\n\n")

    return {
        "txt": ruta_txt,
        "json": ruta_json,
    }
