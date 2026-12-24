import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from audio import preparar_audio
from entorno import configurar_entorno


class PreparacionConFFmpeg(unittest.TestCase):
    """Ejercita los binarios instalados con señales PCM generadas en memoria."""

    def preparar(self, segundo=None, modo="auto"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        ruta = base / "entrada.wav"
        canales = 1 if segundo is None else 2
        with wave.open(str(ruta), "wb") as wav:
            wav.setparams((canales, 2, 16000, 0, "NONE", "NONE"))
            for i in range(2000):
                x = round(5000 * math.sin(i * 0.1))
                par = [x] if segundo is None else [x, segundo(i, x)]
                wav.writeframesraw(struct.pack("<" + "h" * canales, *par))
        resultado = preparar_audio(ruta, base / "temp", modo_canales=modo)
        self.assertEqual(resultado["metadata"]["source_path"], ruta.name)
        ondas = []
        for archivo in resultado["audio_files"]:
            with wave.open(str(archivo), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getframerate()), (1, 16000))
                ondas.append([v for (v,) in struct.iter_unpack("<h", wav.readframes(2000))])
        return resultado["strategy"], ondas

    def test_prepara_la_misma_pista_que_inspecciona(self):
        with tempfile.TemporaryDirectory() as tmp:
            entrada = Path(tmp) / "pistas.mka"
            subprocess.run(
                [
                    configurar_entorno()["ffmpeg"],
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=16000:duration=0.2",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=16000:cl=stereo",
                    "-map",
                    "0:a",
                    "-map",
                    "1:a",
                    "-t",
                    "0.2",
                    "-disposition:a:0",
                    "0",
                    "-disposition:a:1",
                    "0",
                    "-c:a",
                    "pcm_s16le",
                    str(entrada),
                ],
                check=True,
            )
            resultado = preparar_audio(entrada, tmp)
            self.assertEqual(resultado["metadata"]["channels"], 1)
            with wave.open(str(resultado["audio_files"][0]), "rb") as wav:
                pico = max(abs(v) for (v,) in struct.iter_unpack("<h", wav.readframes(3200)))
            self.assertGreater(pico, 1000)

    def test_mono(self):
        self.assertEqual(self.preparar()[0], "mono")

    def test_estereo_diferenciado(self):
        estrategia, ondas = self.preparar(lambda i, x: round(4000 * math.sin(i * 0.3)))
        self.assertEqual(estrategia, "per_channel")
        self.assertNotEqual(ondas[0], ondas[1])
        self.assertTrue(all(max(onda) > 1000 for onda in ondas))

    def test_duplicados_y_polaridad_invertida(self):
        for signo in (1, -1):
            with self.subTest(signo=signo):
                estrategia, ondas = self.preparar(lambda i, x, signo=signo: signo * x)
                self.assertEqual(estrategia, "mono")
                self.assertGreater(max(ondas[0]), 1000)

    def test_modos_forzados(self):
        self.assertEqual(self.preparar(lambda i, x: x, "separados")[0], "per_channel")
        self.assertEqual(self.preparar(lambda i, x: i, "mono")[0], "mono")
