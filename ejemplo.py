"""Ejecuta una llamada de prueba desde la raíz del proyecto."""

import argparse
from pathlib import Path

from main_function import procesar_llamada

if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Transcribe una conversación local.")
    parser.add_argument(
        "archivo", nargs="?", type=Path, default=base / "input" / "axon_test_30s.mp3"
    )
    resultado = procesar_llamada(
        archivo_entrada=parser.parse_args().archivo,
        idioma="es",
        modo_canales="auto",
        modo_transcripcion="calidad",
        dispositivo_asr="cpu",
        dispositivo_diarizacion="cpu",
        min_hablantes=2,
        max_hablantes=2,
        carpeta_temp=base / "temp",
        carpeta_salida=base / "output",
        nombre_experimento="prueba_2_calidad",
    )

    print(resultado["txt"])
    print(resultado["json"])
