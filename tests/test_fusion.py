import json
import tempfile
import unittest
from pathlib import Path

from fusion import agrupar_intervenciones, alinear_palabras, fusionar_ramas


class Alineacion(unittest.TestCase):
    def setUp(self):
        self.palabras = [
            {"word": token, "start": i, "end": i + 1}
            for i, token in enumerate(("No", " puedo", " pagar"))
        ]
        self.segmento = {"text": "No puedo pagar", "start": 0, "end": 3, "words": self.palabras}
        self.turnos = [
            {"speaker": "SPEAKER_00", "start": 0, "end": 2},
            {"speaker": "SPEAKER_01", "start": 2, "end": 3},
        ]

    def alinear(self):
        return alinear_palabras({"segments": [self.segmento]}, self.turnos, "MONO")

    def test_no_puedo_pagar_con_tiempos_parciales(self):
        for i in range(3):
            with self.subTest(posicion=i):
                self.palabras[i]["start"] = None
                unidades, stats = self.alinear()
                self.assertEqual([u["text"] for u in unidades], ["No puedo pagar"])
                self.assertEqual(stats["segment_fallback_units"], 1)
                self.assertEqual(unidades[0]["alignment_method"], "segment_overlap")
                self.palabras[i]["start"] = i

    def test_tiempos_desordenados_conservan_el_orden_del_texto(self):
        self.palabras[0].update(start=2, end=3)
        unidades, stats = self.alinear()
        self.assertEqual(stats["segment_fallback_units"], 1)
        self.assertEqual([u["text"] for u in unidades], ["No puedo pagar"])

    def test_tiempos_completos_conservan_cambios_de_voz(self):
        unidades, stats = self.alinear()
        segmentos = agrupar_intervenciones(unidades)
        self.assertEqual(stats["word_units"], 3)
        self.assertEqual(
            [(s["speaker"], s["text"]) for s in segmentos],
            [("SPEAKER_00", "No puedo"), ("SPEAKER_01", "pagar")],
        )

    def test_texto_de_segmento_o_tokens_incompletos(self):
        self.segmento["text"] = ""
        self.palabras[0]["end"] = float("nan")
        self.assertEqual(self.alinear()[0][0]["text"], "No puedo pagar")
        self.segmento["text"] = "No puedo pagar"
        self.palabras.pop(0)
        self.assertEqual(self.alinear()[0][0]["text"], "No puedo pagar")

    def test_datos_irreconciliables_se_informan(self):
        self.segmento["words"] = []
        self.segmento["end"] = None
        with self.assertRaisesRegex(ValueError, "intervalo"):
            self.alinear()
        self.segmento["words"] = self.palabras
        self.segmento["text"] = "Sí puedo cobrar"
        with self.assertRaisesRegex(ValueError, "incompatibles"):
            self.alinear()
        with self.assertRaisesRegex(ValueError, "sin segmentos"):
            alinear_palabras({"text": "No puedo pagar"}, [], "MONO")

    def test_con_y_sin_evidencia_temporal(self):
        self.turnos = []
        u, stats = self.alinear()
        self.assertEqual({x["speaker"] for x in u}, {"UNKNOWN"})
        self.assertEqual(stats["unknown_assignments"], 3)
        self.turnos = [{"start": 5, "end": 6, "speaker": "SPEAKER_01"}]
        u, stats = self.alinear()
        self.assertEqual(stats["nearest_assignments"], 3)
        self.assertEqual(u[0]["confidence"], 0)

    def test_txt_json_y_nombres_externos(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            w, d = base / "whisper.json", base / "diar.json"
            self.palabras[0]["start"] = None
            w.write_text(json.dumps({"segments": [self.segmento]}), encoding="utf-8")
            d.write_text(json.dumps(self.turnos), encoding="utf-8")
            for agente, cliente in (
                (None, None),
                (" ", ""),
                ("Agente ficticio", "Cliente esperado"),
            ):
                with self.subTest(agente=agente):
                    rutas = fusionar_ramas(
                        ramas=[
                            {
                                "label": "MONO",
                                "audio": base / "mono.wav",
                                "transcripcion_json": w,
                                "diarizacion_json": d,
                            }
                        ],
                        archivo_origen="llamada.mp3",
                        metadata_audio={},
                        estrategia_audio="mono",
                        idioma="es",
                        carpeta_salida=base,
                        nombre_ejecutivo=agente,
                        nombre_cliente=cliente,
                    )
                    data = json.loads(rutas["json"].read_text("utf-8"))
                    self.assertEqual(
                        data["participants"]["agent"]["name"], (agente or "").strip() or None
                    )
                    self.assertEqual(
                        data["participants"]["expected_client"]["name"], cliente or None
                    )
                    self.assertFalse(
                        data["identity_constraints"]["speaker_identity_assignment_performed"]
                    )
                    self.assertTrue(
                        all(
                            set(s) == {"speaker_id", "audio_side"}
                            for s in data["detected_speakers"]
                        )
                    )
                    self.assertEqual(data["segments"][0]["text"], "No puedo pagar")
                    self.assertEqual(
                        rutas["txt"].read_text("utf-8"),
                        "[00:00:00 --> 00:00:03] SPEAKER_00:\nNo puedo pagar\n\n",
                    )
                    self.assertEqual(
                        data["processing"]["branches_processed"][0]["audio"], "mono.wav"
                    )
