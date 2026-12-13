from pathlib import Path

from audio import preparar_audio
from diarizacion import diarizar
from transcripcion import transcribir
from fusion import fusionar_ramas


# ============================================================
# CONFIGURACIÓN DE LA LLAMADA
# EDITAR SOLO ESTA SECCIÓN
# ============================================================

ARCHIVO_ENTRADA = "input/axon_callcenter_es_01.mp3"

# Ejecutivo conocido/confirmado.
EJECUTIVO = "Ejecutivo_001"

# Persona a quien se esperaba contactar.
# NO implica que efectivamente sea quien respondió.
CLIENTE_ESPERADO = "Cliente_001"

TERCEROS_POSIBLES = True


# ============================================================
# CONFIGURACIÓN DE PROCESAMIENTO
# Normalmente no es necesario modificar esta sección
# ============================================================

IDIOMA = "es"

# En audio mono/mezclado permitimos varios hablantes.
MIN_HABLANTES = 2
MAX_HABLANTES = 4

# En dual-channel cada lado puede contener más de una persona.
MIN_HABLANTES_POR_CANAL = 1
MAX_HABLANTES_POR_CANAL = 3

# "auto"      -> inspecciona y decide
# "mono"      -> fuerza mezcla a mono
# "separados" -> fuerza procesamiento por canal si el archivo es estéreo
MODO_CANALES = "auto"

# Correlación cercana a 1 suele indicar dos canales prácticamente duplicados.
UMBRAL_CORRELACION_DUPLICADO = 0.95

# "calidad" -> Whisper large-v3
# "rapido"  -> large-v3-turbo en Mac
MODO_TRANSCRIPCION = "calidad"

CARPETA_TEMP = "temp"
CARPETA_SALIDA = "output"


def procesar_rama(
    audio,
    etiqueta_rama,
    speaker_prefix,
    min_speakers,
    max_speakers,
):
    print(f"\n--- Procesando {etiqueta_rama} ---")

    resultado_diarizacion = diarizar(
        audio_entrada=audio,
        carpeta_temp=CARPETA_TEMP,
        nombre_salida=f"diarizacion_{etiqueta_rama.lower()}",
        speaker_prefix=speaker_prefix,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    resultado_transcripcion = transcribir(
        audio_entrada=audio,
        carpeta_temp=CARPETA_TEMP,
        nombre_salida=f"transcripcion_{etiqueta_rama.lower()}",
        idioma=IDIOMA,
        modo=MODO_TRANSCRIPCION,
    )

    return {
        "label": etiqueta_rama,
        "audio": str(audio),
        "diarizacion_json": resultado_diarizacion["json_exclusiva"],
        "transcripcion_json": resultado_transcripcion["json"],
        "modelo_diarizacion": resultado_diarizacion["modelo"],
        "modelo_transcripcion": resultado_transcripcion["modelo"],
        "backend_transcripcion": resultado_transcripcion["backend"],
    }


def main() -> None:
    archivo = Path(ARCHIVO_ENTRADA)

    print("=" * 72)
    print("CALL TRANSCRIBER v0.2")
    print("=" * 72)
    print(f"Archivo:          {archivo}")
    print(f"Ejecutivo:        {EJECUTIVO}")
    print(f"Cliente esperado: {CLIENTE_ESPERADO}")
    print(f"Modo canales:     {MODO_CANALES}")
    print(f"Modo ASR:         {MODO_TRANSCRIPCION}")
    print("=" * 72)

    print("\n[1/4] Inspeccionando y preparando audio...")
    preparacion = preparar_audio(
        archivo_entrada=archivo,
        carpeta_temp=CARPETA_TEMP,
        modo_canales=MODO_CANALES,
        umbral_correlacion_duplicado=UMBRAL_CORRELACION_DUPLICADO,
    )

    estrategia = preparacion["strategy"]
    metadata_audio = preparacion["metadata"]

    print(f"\nEstrategia seleccionada: {estrategia}")

    ramas = []

    print("\n[2/4 + 3/4] Diarización y transcripción...")

    if estrategia == "mono":
        ramas.append(
            procesar_rama(
                audio=preparacion["audio_files"][0],
                etiqueta_rama="MONO",
                speaker_prefix="",
                min_speakers=MIN_HABLANTES,
                max_speakers=MAX_HABLANTES,
            )
        )

    elif estrategia == "per_channel":
        ramas.append(
            procesar_rama(
                audio=preparacion["audio_files"][0],
                etiqueta_rama="SIDE_A",
                speaker_prefix="SIDE_A_",
                min_speakers=MIN_HABLANTES_POR_CANAL,
                max_speakers=MAX_HABLANTES_POR_CANAL,
            )
        )
        ramas.append(
            procesar_rama(
                audio=preparacion["audio_files"][1],
                etiqueta_rama="SIDE_B",
                speaker_prefix="SIDE_B_",
                min_speakers=MIN_HABLANTES_POR_CANAL,
                max_speakers=MAX_HABLANTES_POR_CANAL,
            )
        )

    else:
        raise RuntimeError(f"Estrategia no soportada: {estrategia}")

    print("\n[4/4] Fusionando resultados...")
    rutas = fusionar_ramas(
        ramas=ramas,
        archivo_origen=archivo,
        metadata_audio=metadata_audio,
        estrategia_audio=estrategia,
        ejecutivo=EJECUTIVO,
        cliente_esperado=CLIENTE_ESPERADO,
        terceros_posibles=TERCEROS_POSIBLES,
        idioma=IDIOMA,
        carpeta_salida=CARPETA_SALIDA,
    )

    print("\n" + "=" * 72)
    print("PROCESO TERMINADO")
    print("=" * 72)
    print(f"TXT : {rutas['txt']}")
    print(f"JSON: {rutas['json']}")


if __name__ == "__main__":
    main()
