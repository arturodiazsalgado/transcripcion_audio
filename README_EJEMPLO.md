# Transcripción local de conversaciones

Este proyecto nació de una pregunta práctica al revisar llamadas de *call center*. ¿Cómo volver al momento en que se habló de un pago y reutilizar ese diálogo en otro análisis? A partir de una grabación, Python genera un TXT para leer los turnos de voz y un JSON con el texto, los tiempos y las decisiones del procesamiento.

La diarización y el reconocimiento de voz se ejecutan en el equipo. Puedes trabajar con entrevistas, reuniones y llamadas sin pagar por minuto a un servicio de transcripción. El JSON también sirve de entrada para un análisis posterior con Python o con un modelo de lenguaje. Esa etapa queda a cargo de quien use los resultados.

## De la grabación al diálogo

1. **Preparar el audio.** FFprobe identifica el primer flujo de audio. FFmpeg prepara PCM mono a 16 kHz. En estéreo automático, el programa compara los canales mediante la correlación de Pearson. Si difieren, procesa cada lado. Si son copias muy correlacionadas, procesa una sola rama. Para copias con polaridad invertida elige el canal con mayor energía. Los archivos con más de dos canales se mezclan a mono.
2. **Distinguir voces.** Community-1 de pyannote estima turnos acústicos dentro de los límites de hablantes indicados. Se conserva la diarización normal y la exclusiva en los archivos intermedios. La fusión usa la exclusiva.
3. **Reconocer palabras.** El modo `rapido` carga Whisper large-v3-turbo y `calidad` carga large-v3. Windows y Linux usan Faster Whisper con CTranslate2. Apple Silicon usa MLX Whisper. Ambos solicitan tiempos por palabra.
4. **Alinear y exportar.** La fusión elige la voz con mayor solapamiento temporal y agrupa unidades consecutivas de la misma voz y canal con pausas de hasta 1,5 segundos. Cuando falta el tiempo de una palabra, conserva el texto del segmento con sus tiempos globales. Sin solapamiento usa el turno más cercano y registra confianza cero. Sin diarización usa `UNKNOWN`.

## Preparar el entorno

Parte de una terminal en la raíz del repositorio y de Python 3.12 de 64 bits. Reserva espacio para los paquetes, los pesos de los modelos y los WAV temporales. La instalación y la primera descarga requieren acceso a Internet. La cantidad de memoria necesaria depende del modelo y del dispositivo.

| Sistema | Transcripción | Diarización |
| --- | --- | --- |
| Windows x64 | Faster Whisper en CPU o NVIDIA | PyTorch en CPU o CUDA si la instalación lo admite |
| Linux x86-64 | Faster Whisper en CPU o NVIDIA | El perfil de instalación usa PyTorch CPU |
| macOS 14 o posterior en Apple Silicon | MLX Whisper con Python arm64 nativo | PyTorch CPU |

La integración con modelos se comprobó en Windows x64 con Python 3.12.10. Para Linux y macOS se comprobó la resolución de dependencias. La ejecución nativa en esos dos sistemas queda pendiente.

### Windows con PowerShell

Instala una distribución **compartida** de FFmpeg. TorchCodec necesita las DLL junto con los ejecutables. El detector revisa las carpetas del `PATH` y las instalaciones habituales de WinGet. Si usas una ubicación distinta, define `FFMPEG_SHARED` en la sesión con la ruta absoluta al directorio `bin`. [Instalación de TorchCodec](https://pypi.org/project/torchcodec/1.0.0/)

```powershell
winget install --id Gyan.FFmpeg.Shared -e
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/windows.txt
```

### Linux

Instala Python 3.12 con soporte para `venv` y el paquete FFmpeg de tu distribución. En Debian o Ubuntu donde Python 3.12 ya esté disponible, los comandos son los siguientes.

```bash
sudo apt install ffmpeg python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/linux.txt
```

El archivo selecciona la rueda CPU de PyTorch del índice oficial. FFmpeg, FFprobe y las bibliotecas compartidas deben estar disponibles para el usuario que ejecute Python. [Distribuciones de PyTorch](https://pytorch.org/get-started/locally/)

### macOS con Apple Silicon

Con Homebrew y una terminal arm64, instala Python y FFmpeg y crea el entorno local.

```bash
brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/macos.txt
```

### Comprobar la instalación y obtener los modelos

```bash
python -m pip check
python entorno.py
python -m unittest discover -s tests -v
```

El diagnóstico localiza FFmpeg y FFprobe y decodifica un WAV pequeño con TorchCodec. Para la primera transcripción, inicia sesión en Hugging Face, acepta las condiciones de acceso a Community-1 y autentica la terminal con un token de lectura. Introduce el token en el indicador interactivo. El programa también necesita descargar el modelo ASR del modo elegido. [Acceso a Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

```bash
hf auth login
hf auth whoami
```

Una vez guardados todos los pesos del modo elegido, puedes ejecutar el proceso con `HF_HUB_OFFLINE=1` en el entorno. Por ejemplo, en PowerShell, usa `$env:HF_HUB_OFFLINE='1'` y en Bash, `export HF_HUB_OFFLINE=1`.

### CPU y GPU por separado

En Windows y Linux, los valores predeterminados usan CPU para las dos etapas. Para acelerar solo la transcripción, indica `dispositivo_asr="cuda"` y conserva `dispositivo_diarizacion="cpu"`. Faster Whisper usa `int8` en CPU e `int8_float16` en NVIDIA. Para este último hacen falta una GPU que admita el tipo de cálculo, un controlador compatible, cuBLAS de CUDA 12 y cuDNN 9 para CUDA 12. En Windows, `CUDA_BIN` y `CUDNN_BIN` permiten elegir las carpetas cuando coexisten instalaciones. En Linux las bibliotecas deben ser localizables al arrancar Python. [Requisitos NVIDIA de Faster Whisper](https://github.com/SYSTRAN/faster-whisper#gpu)

```bash
python entorno.py --cuda
```

Ese diagnóstico comprueba CTranslate2. Para usar CUDA también en la diarización, elige una compilación de PyTorch 2.15.0 compatible con el controlador y comprueba `python -c "import torch; print(torch.cuda.is_available())"`. En Linux, usa un entorno separado para esa variante y, tras instalar el PyTorch CUDA, instala `python -m pip install -r requirements/common.txt faster-whisper==1.2.1 ctranslate2==4.9.3 av==18.1.1`. En Apple Silicon, deja el dispositivo ASR en su valor predeterminado. El backend efectivo se registra como `mlx`. [Selector de PyTorch](https://pytorch.org/get-started/locally/)

## Primera transcripción

Guarda una grabación que puedas procesar como `input/llamada.mp3`. Puedes ejecutar el ejemplo incluido con `python ejemplo.py input/llamada.mp3` o llamar directamente a la función desde Python.

```python
from main_function import procesar_llamada

resultado = procesar_llamada(
    archivo_entrada="input/llamada.mp3",
    idioma="es",
    modo_canales="auto",
    modo_transcripcion="rapido",
    min_hablantes=2,
    max_hablantes=2,
    nombre_experimento="prueba_01",
)
print(resultado["txt"])
print(resultado["json"])
```

Este ejemplo genera `output/llamada__rapido__asr-cpu__diar-cpu__spk2-2__prueba_01.txt` y su JSON homónimo. La función devuelve ambas rutas como objetos `Path`, además de la estrategia, los tiempos y los datos por rama. Los nombres de personas quedan fuera del identificador de salida. Usa un nombre de archivo de entrada que también sea adecuado para compartir.

### Parámetros de procesar_llamada

Todos se pasan por nombre.

| Parámetro | Valor inicial | Efecto |
| --- | --- | --- |
| `archivo_entrada` | Obligatorio | Ruta al audio, como texto o `Path`. |
| `idioma` | `"es"` | Código de idioma enviado al reconocedor. |
| `modo_canales` | `"auto"` | `mono` fuerza la mezcla. `separados` divide los archivos estéreo. |
| `umbral_correlacion_duplicado` | `0.95` | Umbral de correlación absoluta en modo automático, de 0 a 1. |
| `min_hablantes`, `max_hablantes` | `2`, `3` | Límites de diarización para mono. Usa el mismo valor si conoces el número. |
| `min_hablantes_por_canal`, `max_hablantes_por_canal` | `1`, `2` | Límites para cada lado de un estéreo separado. |
| `modo_transcripcion` | `"rapido"` | Selecciona large-v3-turbo o, con `calidad`, large-v3. |
| `dispositivo_asr` | `"cpu"` | En Faster Whisper admite `cpu` y `cuda`. En Apple Silicon la selección efectiva es MLX. |
| `dispositivo_diarizacion` | `"cpu"` | Admite `cpu` y `cuda` con PyTorch compatible. |
| `nombre_ejecutivo`, `nombre_cliente` | `None` | Metadatos externos. El segundo corresponde al cliente esperado. Los valores omitidos o en blanco se guardan como `null`. |
| `terceros_posibles` | `True` | Registra si pueden intervenir terceros. |
| `carpeta_temp`, `carpeta_salida` | `"temp"`, `"output"` | Ubicación de WAV y JSON intermedios y de resultados finales, respectivamente. |
| `nombre_experimento` | `None` | Sufijo para distinguir repeticiones, modelos o ajustes. |

El nombre de salida incluye audio, modo ASR, dispositivos solicitados y límites de hablantes mono. Cambiar solo el idioma, el umbral o los límites por canal puede dar el mismo nombre. Asigna un sufijo distinto para conservar cada resultado y carpetas temporales distintas para ejecuciones simultáneas.

## Cómo leer las salidas

Ejemplo ficticio de una intervención del TXT. Los tiempos se muestran en segundos enteros.

```text
[00:00:02 --> 00:00:05] SPEAKER_00:
¿Pudo realizar el pago?
```

Este fragmento del JSON 1.1 corresponde al mismo turno. Los tiempos en el JSON admiten fracciones de segundo.

```json
{
  "participants": {
    "agent": {"name": null},
    "expected_client": {"name": null},
    "third_parties": {"possible": true}
  },
  "segments": [{
    "start": 2.0, "end": 5.0, "speaker": "SPEAKER_00", "audio_side": "MONO",
    "speaker_overlap_confidence": 1.0, "alignment_method": "word_level",
    "text": "¿Pudo realizar el pago?"
  }]
}
```

`call` registra el archivo, su duración, la estrategia de canales, la fecha UTC y el identificador. `processing` contiene parámetros solicitados y efectivos, modelos, versiones, hardware, tiempos por etapa y estadísticas de alineación. `detected_speakers` enumera las etiquetas acústicas y su canal. `identity_constraints` recoge los límites de atribución. Una etiqueta como `SIDE_A_SPEAKER_00` solo tiene sentido dentro de su grabación. Que el archivo lleve un nombre de cliente esperado deja abierta la identidad de quien contestó.

## Estructura del repositorio

| Archivo | Responsabilidad |
| --- | --- |
| `main_function.py` | Expone la función pública y coordina las etapas, los tiempos y las salidas. |
| `entorno.py` | Localiza FFmpeg y las bibliotecas nativas y diagnostica el entorno. |
| `audio.py` | Inspecciona, normaliza y compara los canales. |
| `diarizacion.py` | Ejecuta Community-1 y escribe los turnos por voz. |
| `transcripcion.py` | Selecciona el backend y solicita tiempos de palabra. |
| `fusion.py` | Alinea los turnos, conserva el texto y genera los archivos. |
| `ejemplo.py`, `benchmark.py` | Ejecutan una llamada y comparan configuraciones. |
| `requirements/`, `tests/` | Perfiles de instalación y pruebas de regresión. |
| `input/`, `temp/`, `output/` | Grabaciones propias, intermedios y resultados locales. |

## Medir el rendimiento

Ejecuta `python benchmark.py input/llamada.mp3` con un audio corto. El script compara large-v3 en CPU y, cuando está disponible, ASR en NVIDIA, manteniendo la diarización en CPU. En Apple Silicon usa la configuración MLX. El CSV de cada ejecución queda en `output/` junto con las transcripciones.

Para comparar, usa el mismo archivo y límites de hablantes, descarga los modelos previamente y distingue ejecuciones en frío y en caliente. Registra varias repeticiones por configuración, sus versiones y su dispositivo efectivo. El factor de tiempo real (RTF) divide los segundos de procesamiento por los segundos de audio. Un RTF de 0,5 significa que esa etapa tardó la mitad de lo que dura la grabación. El tiempo total registrado llega hasta el final de la fusión y excluye el enriquecimiento final del JSON y la presentación del resumen. Para medir calidad harían falta referencias revisadas y métricas de transcripción y diarización.

## Limitaciones y privacidad

- El ruido, la superposición de voces y los límites de hablantes pueden cambiar el resultado. Vuelve al audio al interpretar una negación, una fecha o una cantidad. La confianza de solapamiento expresa acuerdo temporal y no mide precisión lingüística.
- La correlación es una heurística. Escucha ambos canales si la estrategia elegida parece inadecuada. Con tiempos parciales se pierde resolución dentro del segmento. Si el ASR entrega texto imposible de alinear, la fusión informa del error.
- Los nombres, el contenido, los archivos intermedios y el registro del equipo pueden ser sensibles. Procesa material autorizado, limita el acceso a las tres carpetas de datos y revisa el JSON antes de compartirlo. Elige carpetas fuera de servicios de sincronización cuando necesites mantener los archivos exclusivamente en el equipo.
- El programa desactiva por defecto las métricas opcionales de pyannote en el proceso y respeta una elección explícita de `PYANNOTE_METRICS_ENABLED`. Los modelos se almacenan en la caché de Hugging Face.

## Fuentes y atribuciones

Durante el desarrollo se utilizó la llamada de facturación en español `1757078926.92210` de **AxonData** y un recorte de sus primeros 30 segundos. El corpus se publica bajo **CC BY-NC 4.0**. Conserva la atribución, las condiciones de uso no comercial y la indicación de los recortes cuando corresponda. Para ejecutar el proyecto puedes aportar tu propia grabación. [Fuente de AxonData](https://huggingface.co/datasets/AxonData/spanish-contact-center-audio-dataset) · [Licencia de la muestra](https://creativecommons.org/licenses/by-nc/4.0/deed.es)

Los modelos y los motores tienen condiciones propias. Consulta las fichas correspondientes a tu backend, además de las condiciones de acceso a Community-1. [Whisper de OpenAI](https://github.com/openai/whisper#license) · [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) · [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) · [MLX Whisper](https://pypi.org/project/mlx-whisper/) · [FFmpeg](https://ffmpeg.org/legal.html)

Para futuras evaluaciones se propone repetir el protocolo en equipos Linux y Apple Silicon y medir errores de texto y de atribución en grabaciones con referencias autorizadas.
