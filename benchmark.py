from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from entorno import configurar_entorno, es_apple_silicon, verificar_cuda_asr
from main_function import procesar_llamada

ARCHIVO = "input/axon_test_30s.mp3"

MIN_SPEAKERS = 2
MAX_SPEAKERS = 2

RUN_ID = datetime.now().strftime("run_%Y%m%d_%H%M%S")

CARPETA_SALIDA = Path("output")

CSV_SALIDA = CARPETA_SALIDA / f"benchmark_{RUN_ID}.csv"


PRUEBAS = [
    {"nombre": "large_cpu_cpu", "modo": "calidad", "asr": "cpu", "diar": "cpu"},
    {"nombre": "large_cuda_cpu", "modo": "calidad", "asr": "cuda", "diar": "cpu"},
]


def guardar_csv(resultados: list[dict]) -> None:

    if not resultados:
        return

    columnas = list(resultados[0].keys())

    with CSV_SALIDA.open("w", newline="", encoding="utf-8-sig") as archivo_csv:
        writer = csv.DictWriter(archivo_csv, fieldnames=columnas)

        writer.writeheader()

        writer.writerows(resultados)


def probar_torchcodec(archivo: str = ARCHIVO) -> None:

    print("=" * 80)
    print("COMPROBACIÓN TORCHCODEC / FFMPEG")
    print("=" * 80)

    print(f"FFmpeg: {configurar_entorno()['ffmpeg']}")

    try:
        from torchcodec.decoders import AudioDecoder

        decoder = AudioDecoder(archivo)
        inicio = decoder.metadata.begin_stream_seconds or 0.0
        muestras = decoder.get_samples_played_in_range(inicio, inicio + 1.0)
        if not muestras.data.numel():
            raise RuntimeError("TorchCodec no decodificó muestras.")
        print("TorchCodec decode: OK")

    except Exception as error:
        print("\nTorchCodec decode: ERROR")

        print(f"{type(error).__name__}: {error}")

        raise

    print("=" * 80)


def main(archivo: str = ARCHIVO) -> None:

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    configurar_entorno()
    pruebas = list(PRUEBAS)
    if es_apple_silicon():
        pruebas = [
            dict(prueba, nombre="large_mlx_cpu") for prueba in pruebas if prueba["asr"] == "cpu"
        ]
    if any(prueba["asr"] == "cuda" for prueba in pruebas):
        try:
            verificar_cuda_asr()
        except (RuntimeError, OSError) as error:
            print(f"Se omiten las pruebas de transcripción con CUDA. {error}")
            pruebas = [prueba for prueba in pruebas if prueba["asr"] != "cuda"]

    if not pruebas:
        raise RuntimeError("No hay pruebas disponibles con esta configuración.")

    probar_torchcodec(archivo)

    resultados = []

    inicio_benchmark = time.perf_counter()

    total_pruebas = len(pruebas)

    print()
    print("=" * 80)
    print("BENCHMARK CALL TRANSCRIBER")
    print("=" * 80)

    print(f"Audio:       {archivo}")

    print(f"Speakers:    {MIN_SPEAKERS}-{MAX_SPEAKERS}")

    print(f"Pruebas:     {total_pruebas}")

    print("=" * 80)

    for numero, prueba in enumerate(pruebas, start=1):
        print()
        print("#" * 80)

        print(f"PRUEBA {numero}/{total_pruebas}")

        print("#" * 80)

        print(f"Nombre:          {prueba['nombre']}")

        print(f"Modo ASR:        {prueba['modo']}")

        print(f"ASR device:      {prueba['asr']}")

        print(f"Diar. device:    {prueba['diar']}")

        print(f"Speakers:        {MIN_SPEAKERS}-{MAX_SPEAKERS}")

        print("#" * 80)

        inicio_prueba = time.perf_counter()

        try:
            resultado = procesar_llamada(
                archivo_entrada=archivo,
                modo_transcripcion=prueba["modo"],
                dispositivo_asr=prueba["asr"],
                dispositivo_diarizacion=prueba["diar"],
                min_hablantes=MIN_SPEAKERS,
                max_hablantes=MAX_SPEAKERS,
                nombre_experimento=RUN_ID,
            )

            tiempo_externo = time.perf_counter() - inicio_prueba

            ramas = resultado.get("branches", [])

            primera_rama = ramas[0] if ramas else {}

            speakers = sorted({voz for rama in ramas for voz in rama["speakers_detectados"]})

            timing = resultado.get("timing", {})

            duracion_audio = resultado.get("audio_duration_seconds")

            tiempo_diarizacion = timing.get("diarization")

            tiempo_transcripcion = timing.get("transcription")

            tiempo_total = timing.get("total", tiempo_externo)

            rtf_diarizacion = None
            rtf_transcripcion = None
            rtf_total = None

            if duracion_audio and duracion_audio > 0:
                if tiempo_diarizacion is not None:
                    rtf_diarizacion = tiempo_diarizacion / duracion_audio

                if tiempo_transcripcion is not None:
                    rtf_transcripcion = tiempo_transcripcion / duracion_audio

                if tiempo_total is not None:
                    rtf_total = tiempo_total / duracion_audio

            fila = {
                "run_id": RUN_ID,
                "test": prueba["nombre"],
                "status": "OK",
                "modo_asr": prueba["modo"],
                "asr_device": primera_rama.get("dispositivo_asr_efectivo", prueba["asr"]),
                "diarization_device": prueba["diar"],
                "min_speakers": MIN_SPEAKERS,
                "max_speakers": MAX_SPEAKERS,
                "detected_speakers": len(speakers),
                "speaker_ids": "|".join(speakers),
                "transcription_model": primera_rama.get("modelo_transcripcion", ""),
                "transcription_backend": primera_rama.get("backend_transcripcion", ""),
                "compute_type": primera_rama.get("compute_type_transcripcion", ""),
                "diarization_model": primera_rama.get("modelo_diarizacion", ""),
                "audio_duration_seconds": duracion_audio,
                "diarization_seconds": tiempo_diarizacion,
                "transcription_seconds": tiempo_transcripcion,
                "total_seconds": tiempo_total,
                "diarization_rtf": rtf_diarizacion,
                "transcription_rtf": rtf_transcripcion,
                "total_rtf": rtf_total,
                "json": str(resultado.get("json", "")),
                "txt": str(resultado.get("txt", "")),
                "error": "",
            }

            resultados.append(fila)

            print()
            print("PRUEBA OK")

            print(f"Diarización: {tiempo_diarizacion:.2f} s")

            print(f"Transcripción: {tiempo_transcripcion:.2f} s")

            print(f"Total: {tiempo_total:.2f} s")

            if rtf_transcripcion is not None:
                print(f"RTF ASR: {rtf_transcripcion:.3f}")

        except Exception as error:
            tiempo_externo = time.perf_counter() - inicio_prueba

            fila = {
                "run_id": RUN_ID,
                "test": prueba["nombre"],
                "status": "ERROR",
                "modo_asr": prueba["modo"],
                "asr_device": prueba["asr"],
                "diarization_device": prueba["diar"],
                "min_speakers": MIN_SPEAKERS,
                "max_speakers": MAX_SPEAKERS,
                "detected_speakers": "",
                "speaker_ids": "",
                "transcription_model": "",
                "transcription_backend": "",
                "compute_type": "",
                "diarization_model": "",
                "audio_duration_seconds": "",
                "diarization_seconds": "",
                "transcription_seconds": "",
                "total_seconds": tiempo_externo,
                "diarization_rtf": "",
                "transcription_rtf": "",
                "total_rtf": "",
                "json": "",
                "txt": "",
                "error": (f"{type(error).__name__}: {error}"),
            }

            resultados.append(fila)

            print()
            print("PRUEBA FALLIDA")

            print(f"{type(error).__name__}: {error}")

        guardar_csv(resultados)

    tiempo_benchmark = time.perf_counter() - inicio_benchmark

    exitosas = sum(fila["status"] == "OK" for fila in resultados)

    fallidas = len(resultados) - exitosas

    print()
    print("=" * 80)
    print("BENCHMARK TERMINADO")
    print("=" * 80)

    print(f"Pruebas totales : {len(resultados)}")

    print(f"Exitosas        : {exitosas}")

    print(f"Fallidas        : {fallidas}")

    print(f"Tiempo total    : {tiempo_benchmark:.2f} s")

    print(f"CSV             : {CSV_SALIDA}")

    print("=" * 80)

    if fallidas:
        raise RuntimeError(f"{fallidas} prueba(s) de benchmark fallaron. Revisa el CSV.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara dispositivos con una grabación corta.")
    parser.add_argument("archivo", nargs="?", default=ARCHIVO)
    main(parser.parse_args().archivo)
