import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import main_function
import transcripcion


class Flujo(unittest.TestCase):
    def test_ramas_separadas_y_salida_previa(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            entrada = base / "llamada.wav"
            entrada.touch()
            (base / "llamada.txt").write_text("conservar", encoding="utf-8")
            (base / "llamada.json").write_text("conservar", encoding="utf-8")
            preparacion = {
                "strategy": "per_channel",
                "audio_files": ["a.wav", "b.wav"],
                "metadata": {"duration_seconds": 3},
            }

            def diarizar(**args):
                ruta = base / (args["nombre_salida"] + ".json")
                voz = args["speaker_prefix"] + "SPEAKER_00"
                ruta.write_text(
                    json.dumps([{"start": 0, "end": 3, "speaker": voz}]), encoding="utf-8"
                )
                return {
                    "json_exclusiva": ruta,
                    "modelo": "simulado",
                    "speakers": [voz],
                    "dispositivo": "cpu",
                }

            def transcribir(**args):
                ruta = base / (args["nombre_salida"] + ".json")
                ruta.write_text(
                    json.dumps({"segments": [{"text": "Hola", "start": 0, "end": 3}]}),
                    encoding="utf-8",
                )
                return {
                    "json": ruta,
                    "modelo": "simulado",
                    "backend": "prueba",
                    "dispositivo": "cuda",
                }

            with (
                patch.object(main_function, "preparar_audio", return_value=preparacion),
                patch.object(main_function, "configurar_entorno"),
                patch.object(main_function, "es_apple_silicon", return_value=False),
                patch.object(main_function, "verificar_cuda_asr"),
                patch.object(main_function, "obtener_metadata_sistema", return_value={}),
                patch("diarizacion.diarizar", side_effect=diarizar) as diar,
                patch("transcripcion.transcribir", side_effect=transcribir) as asr,
            ):
                resultado = main_function.procesar_llamada(
                    archivo_entrada=entrada,
                    carpeta_temp=base,
                    carpeta_salida=base,
                    dispositivo_asr="cuda",
                    dispositivo_diarizacion="cpu",
                    min_hablantes_por_canal=1,
                    max_hablantes_por_canal=4,
                    modo_transcripcion="calidad",
                    nombre_experimento="dos_lados",
                )
            for llamada in diar.call_args_list:
                self.assertEqual(
                    (llamada.kwargs["min_speakers"], llamada.kwargs["max_speakers"]), (1, 4)
                )
                self.assertEqual(llamada.kwargs["dispositivo"], "cpu")
            for llamada in asr.call_args_list:
                self.assertEqual(
                    (llamada.kwargs["dispositivo"], llamada.kwargs["modo"]), ("cuda", "calidad")
                )
            datos = json.loads(resultado["json"].read_text("utf-8"))
            self.assertEqual(datos["processing"]["detected_speaker_count"], 2)
            self.assertEqual(
                [s["speaker"] for s in datos["segments"]],
                ["SIDE_A_SPEAKER_00", "SIDE_B_SPEAKER_00"],
            )
            self.assertEqual(len(datos["processing"]["timing_seconds"]["branches"]), 2)
            self.assertEqual(datos["call"]["output_id"], resultado["txt"].stem)
            for ext in ("json", "txt"):
                self.assertEqual((base / f"llamada.{ext}").read_text("utf-8"), "conservar")

    def test_modelos_y_parametros_sin_descargas(self):
        entrada = Path("ejemplo.wav")
        ctor = Mock()
        ctor.return_value.transcribe.return_value = (iter([]), SimpleNamespace(language="es"))
        mlx = Mock(return_value={"segments": []})
        with patch.dict(
            "sys.modules",
            faster_whisper=SimpleNamespace(WhisperModel=ctor),
            mlx_whisper=SimpleNamespace(transcribe=mlx),
        ):
            for modo, modelo, modelo_mlx in (
                ("calidad", "large-v3", "mlx-community/whisper-large-v3-mlx"),
                ("rapido", "large-v3-turbo", "mlx-community/whisper-large-v3-turbo"),
            ):
                for dispositivo, precision in (("cpu", "int8"), ("cuda", "int8_float16")):
                    transcripcion._transcribir_faster_whisper(entrada, "es", modo, dispositivo)
                    ctor.assert_called_with(modelo, device=dispositivo, compute_type=precision)
                    ctor.return_value.transcribe.assert_called_with(
                        str(entrada),
                        language="es",
                        beam_size=5,
                        word_timestamps=True,
                        vad_filter=True,
                    )
                transcripcion._transcribir_mlx(entrada, "es", modo)
                mlx.assert_called_with(
                    str(entrada),
                    path_or_hf_repo=modelo_mlx,
                    language="es",
                    word_timestamps=True,
                    verbose=False,
                )

    def test_validacion_antes_de_cargar_modelos(self):
        for args in (
            {"min_hablantes": 3, "max_hablantes": 2},
            {"min_hablantes_por_canal": 0},
            {"umbral_correlacion_duplicado": float("nan")},
            {"dispositivo_asr": "gpu"},
            {"modo_transcripcion": "desconocido"},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                main_function.procesar_llamada(archivo_entrada="sin-audio", **args)
