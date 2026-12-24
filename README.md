# Transcripción de audio

Este repositorio es una aplicación práctica de modelos de IA de código abierto enfocada en la transcripción de llamadas de *call center*. Entrega la transcripción con marcas de tiempo y etiquetas de hablante en formatos **TXT** y **JSON**. Ambos archivos pueden analizarse posteriormente con modelos de lenguaje (LLM).

La transcripción se realiza localmente, lo que permite mantener un mayor control sobre la información y evita el consumo de créditos de una API externa de transcripción. Una misma llamada se puede transcribir una sola vez y analizar después con distintos objetivos.

## Ejemplo de salida

En este diálogo ficticio, las marcas de tiempo permiten volver a escuchar qué se dijo sobre el pago.

```text
[00:00:02 --> 00:00:05] SPEAKER_00:
¿Pudo realizar el pago?

[00:00:05 --> 00:00:09] SPEAKER_01:
Todavía no. Puedo hacerlo el viernes.
```

La diarización estima cuándo habla cada persona. Las etiquetas `SPEAKER_00` y `SPEAKER_01` distinguen las voces dentro de la llamada. Por sí solas, estas etiquetas no indican quién es el ejecutivo ni quién es el cliente.

## Instalación y uso

Este proyecto fue desarrollado en Python 3.12. Además de los requisitos que se indican a continuación, es necesario contar con una cuenta de Hugging Face y aceptar los términos y condiciones de [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).

Instala [FFmpeg](https://ffmpeg.org/download.html) y comprueba que puedas ejecutar `ffmpeg` y `ffprobe` desde la terminal. En Windows, utiliza la versión **full-shared**, que incluye las DLL necesarias para [TorchCodec](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).

Descarga el repositorio o clónalo con Git.

```bash
git clone https://github.com/arturodiazsalgado/transcripcion_audio.git
cd transcripcion_audio
```

Desde la carpeta del proyecto, crea y activa un entorno virtual e instala las dependencias correspondientes a tu sistema operativo.

### Windows con PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/windows.txt
```

### macOS con Apple Silicon

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/macos.txt
```

### Autenticación y verificación del entorno

Con el entorno virtual activo, inicia sesión en Hugging Face con la misma cuenta que utilizaste para aceptar las condiciones del modelo. Si eliges la opción de autenticación mediante token, genera un [token de lectura](https://huggingface.co/settings/tokens) e ingrésalo cuando la terminal lo solicite.

```bash
hf auth login
hf auth whoami
python entorno.py
```

El último comando comprueba que FFmpeg y FFprobe estén disponibles y que TorchCodec pueda leer un archivo de audio. La primera transcripción puede tardar más debido a la descarga de los modelos.

### Primera transcripción

El siguiente ejemplo muestra cómo utilizar la función `procesar_llamada()` para transcribir una llamada en español con dos hablantes.

Guarda una grabación que tengas permiso para procesar en la carpeta `input/`. Si la carpeta no existe, créala. Abre `ejemplo.py` y ajusta `archivo_entrada` al nombre de tu archivo. En este ejemplo se utiliza un recorte de 30 segundos de la [muestra de AxonData](#audio-de-prueba).

```python
from main_function import procesar_llamada

resultado = procesar_llamada(
    archivo_entrada="input/axon_test_30s.mp3",
    idioma="es",
    modo_canales="auto",
    modo_transcripcion="rapido",
    min_hablantes=2,
    max_hablantes=2,
)

print(resultado["txt"])
print(resultado["json"])
```

Ejecuta el archivo desde la carpeta principal del proyecto.

```bash
python ejemplo.py
```

Al finalizar, el programa muestra las rutas de los dos archivos generados en `output/`.

## Archivos de salida

- **TXT** contiene la transcripción ordenada por intervenciones, con la hora de inicio, la hora de término y la etiqueta de cada hablante.
- **JSON** incluye las intervenciones, las características del audio, los hablantes detectados, los modelos utilizados, los parámetros de ejecución, los datos del equipo y los tiempos de procesamiento.

Los nombres del ejecutivo y del cliente esperado son opcionales. Si se omiten, quedan registrados como `null` en el JSON. Estos datos se guardan como referencia y no se asignan automáticamente a las voces. El cliente esperado puede ser una persona distinta de quien respondió la llamada.

## Estructura del repositorio

| Archivo o carpeta | Descripción |
| :--- | :--- |
| `main_function.py` | Contiene la función `procesar_llamada()`, que coordina el procesamiento. |
| `audio.py` | Inspecciona el audio, compara los canales y prepara la grabación. |
| `diarizacion.py` | Detecta las voces y estima cuándo interviene cada una mediante pyannote.audio. |
| `transcripcion.py` | Transcribe el audio con Whisper y obtiene marcas de tiempo por palabra. |
| `fusion.py` | Asigna las palabras a los hablantes según sus tiempos y genera los archivos TXT y JSON. |
| `entorno.py` | Detecta y configura las bibliotecas necesarias para el procesamiento. |
| `ejemplo.py` | Muestra cómo ejecutar una transcripción. |
| `benchmark.py` | Compara los tiempos de procesamiento y guarda los resultados en un CSV. |
| `requirements/` | Contiene las dependencias comunes y las de cada sistema operativo. |
| `input/` | Audios de entrada. |
| `temp/` | Archivos intermedios del procesamiento. |
| `output/` | Transcripciones y resultados de las pruebas. |

## Parámetros de uso

| Parámetro | Descripción |
| :--- | :--- |
| `archivo_entrada` | Ruta del audio que se desea transcribir. Es el único parámetro obligatorio. |
| `idioma` | Idioma de la conversación. Por defecto, `"es"`. |
| `modo_canales` | `"auto"` compara los canales, `"mono"` los mezcla y `"separados"` procesa cada canal de un audio estéreo por separado. |
| `modo_transcripcion` | `"rapido"` utiliza Whisper large-v3-turbo y `"calidad"` utiliza large-v3. |
| `min_hablantes`, `max_hablantes` | Límites para audio mono. Por defecto, entre 2 y 3 hablantes. |
| `min_hablantes_por_canal`, `max_hablantes_por_canal` | Límites por canal cuando se procesan por separado. Por defecto, entre 1 y 2 hablantes. |
| `dispositivo_asr` | En Windows, `"cpu"` o `"cuda"` para la transcripción. En Apple Silicon se utiliza MLX automáticamente. |
| `dispositivo_diarizacion` | `"cpu"` o `"cuda"` para la diarización. El uso de CUDA en esta etapa requiere que PyTorch detecte la GPU. |
| `nombre_ejecutivo`, `nombre_cliente` | Nombres opcionales del ejecutivo y del cliente esperado. |
| `nombre_experimento` | Identificador que se agrega al nombre de los archivos de salida. Usa uno distinto para conservar varias ejecuciones de la misma prueba. |

### Uso de GPU NVIDIA

En Windows es posible utilizar la GPU para la transcripción y mantener la diarización en CPU. Para esta configuración, revisa los [requisitos de CUDA y cuDNN de faster-whisper](https://github.com/SYSTRAN/faster-whisper#gpu) y ejecuta la siguiente comprobación.

```powershell
python entorno.py --cuda
```

Si la comprobación es satisfactoria, agrega estos dos parámetros a la llamada a `procesar_llamada()`.

```python
dispositivo_asr="cuda",
dispositivo_diarizacion="cpu",
```

## Rendimiento

En la pruebas se procesó el mismo audio mono de 30,1 segundos con Whisper large-v3 en modo `"calidad"` y dos hablantes. Se utilizó un equipo con Windows 11, 24 GB de RAM y una NVIDIA GeForce GTX 1650. La diarización se ejecutó en CPU en ambos casos.

| Dispositivo de transcripción | Diarización | Transcripción | Tiempo total | RTF total |
| :--- | ---: | ---: | ---: | ---: |
| CPU | 23,46 s | 33,73 s | 57,46 s | 1,91 |
| GPU NVIDIA | 25,65 s | 16,40 s | 42,36 s | 1,41 |

El factor de tiempo real (RTF) se calcula dividiendo el tiempo de procesamiento por la duración del audio. Un RTF de 1 indica que procesar una llamada toma el mismo tiempo que escucharla.

Estos resultados corresponden a una ejecución por configuración. Para repetir la comparación con otro audio, ajusta la variable `ARCHIVO` en `benchmark.py` y ejecuta `python benchmark.py`.

## Limitaciones y privacidad

El ruido y las voces superpuestas pueden afectar la transcripción y la asignación de hablantes. Antes de interpretar un monto, una fecha o un compromiso de pago, conviene revisar el fragmento correspondiente de la grabación.

Los audios, los archivos intermedios y las transcripciones pueden contener datos personales. Antes de compartir un JSON, revisa también los nombres, las rutas locales y los datos del equipo.

## Audio de prueba

Para las pruebas se utilizó la llamada [1757078926.92210 de AxonData](https://huggingface.co/datasets/AxonData/spanish-contact-center-audio-dataset/tree/main/Call%20center%20data%20samples%20ES/1757078926.92210%20%28ES%20Billing%20or%20Account%20Issue%20Call%29), del conjunto *Spanish Contact Center Audio Transcription Dataset*. El audio y su transcripción de referencia están disponibles bajo la licencia [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.es).

Para reproducir la prueba con fines no comerciales, guarda el MP3 original en `input/` con el nombre `axon_callcenter_es_01.mp3` y extrae los primeros 30 segundos.

```bash
ffmpeg -i input/axon_callcenter_es_01.mp3 -t 00:00:30 -c:a copy input/axon_test_30s.mp3
```
