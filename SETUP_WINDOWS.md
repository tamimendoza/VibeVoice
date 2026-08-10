# VibeVoice en Windows – Instalación y ejecución

Guía paso a paso para instalar y ejecutar VibeVoice (TTS en español) en **Windows** usando PowerShell o cmd.

## Requisitos

- Windows 10/11 (64 bits)
- Python 3.9 a 3.11 (recomendado: 3.10) — activa **"Add Python to PATH"** durante la instalación
- Git (para clonar el repositorio) — opcional si ya tienes el código
- 24 GB+ de RAM del sistema
- Opcional (recomendado): GPU NVIDIA con 4 GB+ VRAM y driver 560.x+ (CUDA 12.6) para acelerar
- ~15 GB de espacio libre en disco (modelos)

---

## Paso 1: Instalar Python

1. Descarga Python 3.10 desde https://www.python.org/downloads/
2. En el instalador marca la casilla **"Add python.exe to PATH"** y haz clic en **Install Now**.
3. Verifica en una terminal nueva:

```powershell
python --version
```

Debe mostrar algo como `Python 3.10.x`.

---

## Paso 2: Clonar el repositorio

```powershell
git clone https://github.com/vibevoice-community/VibeVoice.git
cd VibeVoice
```

(O copia la carpeta `VibeVoice` al directorio que prefieras y `cd` hasta ella.)

---

## Paso 3: Crear y activar el entorno virtual

```powershell
python -m venv .venv
```

**PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la ejecución de scripts, ejecuta primero:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**cmd:**

```cmd
.venv\Scripts\activate.bat
```

Verás `(.venv)` al inicio de la línea de comandos.

---

## Paso 4: Instalar torch, dependencias y bitsandbytes

### Opción A – CPU (sin GPU NVIDIA)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Opción B – CUDA (GPU NVIDIA, driver 560.x+)

```powershell
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

Después, instala las dependencias del proyecto y bitsandbytes (cuantización 8-bit):

```powershell
pip install -e .
pip install bitsandbytes
```

---

## Paso 5: Configurar el token de Hugging Face

Los modelos son de acceso con autenticación. Crea un token en
https://huggingface.co/settings/tokens y configúralo:

**PowerShell:**

```powershell
$env:HUGGINGFACE_HUB_TOKEN = "tu_token_aqui"
```

**cmd:**

```cmd
set HUGGINGFACE_HUB_TOKEN=tu_token_aqui
```

> El token solo aplica a la ventana actual. Para que persista en cada sesión,
> agrega la línea a tu perfil de PowerShell (`$PROFILE`) o configúralo como
> variable de entorno del sistema.

---

## Paso 6: Descargar los modelos

Descarga los modelos usados por los scripts de TTS y los tokenizadores de Qwen:

```powershell
python - @'
import os
from huggingface_hub import snapshot_download
token = os.environ.get('HUGGINGFACE_HUB_TOKEN')

models = [
    'vibevoice/VibeVoice-1.5B',
    'vibevoice/VibeVoice-7B',
]
for m in models:
    print(f'Descargando {m} ...')
    snapshot_download(repo_id=m, repo_type='model', token=token)
    print(f'Listo: {m}')

qwen = ['Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-7B']
for m in qwen:
    print(f'Descargando tokenizer {m} ...')
    snapshot_download(
        repo_id=m, repo_type='model', token=token,
        allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                        'merges.txt', 'special_tokens_map.json', 'added_tokens.json',
                        'chat_template.jinja']
    )
    print(f'Listo: {m}')
'@
```

Si el token falla, vuelve a ejecutar solo el bloque de los modelos con tu token.

---

## Paso 7: Ejecutar el TTS

### Opción A (recomendada) – Git Bash con los scripts `.sh`

Los scripts `tts_es.sh`, `tts_1.5.sh` y `tts_7B.sh` requieren bash. Instala
**Git for Windows** (https://git-scm.com/download/win) que incluye Git Bash, abre
Git Bash dentro de la carpeta del proyecto y ejecuta:

```bash
./tts_es.sh  ruta/al/texto.txt    # modelo 7B, voz "gustavo"
./tts_1.5.sh ruta/al/texto.txt    # modelo 1.5B, voz "abby"
./tts_7B.sh  ruta/al/texto.txt    # modelo 7B, voz "abby"
```

Sin archivo, pega el texto directamente y presiona Ctrl+D para finalizar.
El audio queda en la carpeta `outputs/`.

### Opción B – PowerShell puro (voz en español con 7B)

```powershell
$env:HF_HUB_OFFLINE = "1"
@'
import torch, os, sys
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

device = 'cpu'
dtype = torch.float32

processor = VibeVoiceProcessor.from_pretrained('vibevoice/VibeVoice-7B')
model = VibeVoiceForConditionalGenerationInference.from_pretrained(
    'vibevoice/VibeVoice-7B',
    torch_dtype=dtype,
    attn_implementation='sdpa',
)
model.to(device).eval()
model.set_ddpm_inference_steps(num_steps=10)

voice_path = os.path.join('demo', 'voices', 'es-gustavo-man.wav')
if not os.path.exists(voice_path):
    print(f'Error: voz no encontrada en {voice_path}')
    sys.exit(1)

inputs = processor(
    text=['Speaker 1: ' + sys.argv[1]],
    voice_samples=[[voice_path]],
    padding=True,
    return_tensors='pt',
    return_attention_mask=True,
)
for k, v in inputs.items():
    if torch.is_tensor(v):
        inputs[k] = v.to(device)

outputs = model.generate(
    **inputs,
    cfg_scale=1.3,
    tokenizer=processor.tokenizer,
    generation_config={'do_sample': False},
    is_prefill=True,
    verbose=True,
)
processor.save_audio(outputs.speech_outputs[0], output_path=sys.argv[2])
print(f'Audio guardado en: {sys.argv[2]}')
'@ | python - "Hola, esto es una prueba de voz en español." "outputs\prueba.wav"
```

Para cambiar de voz, reemplaza `es-gustavo-man.wav` por `es-abby-woman.wav`, y
para cambiar de modelo usa `vibevoice/VibeVoice-1.5B`.

### Opción C – Demo de ejemplo (voces en inglés)

```powershell
$env:HF_HUB_OFFLINE = "1"
python demo/run_local.py --model vibevoice/VibeVoice-1.5B --txt "Speaker 1: Hello, this is a test." --speaker_names Alice
```

---

## Voces en español disponibles

| Archivo                    | Speaker | Modelos          |
|----------------------------|---------|------------------|
| `demo/voices/es-abby-woman.wav`   | abby    | 1.5B / 7B |
| `demo/voices/es-gustavo-man.wav`  | gustavo | 7B        |

---

## Solución de problemas

**`CUDA available: False`**
Instalaste la versión de CPU de torch o el driver no soporta CUDA 12.1:
```powershell
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

**Error de memoria GPU (OOM)**
- Usa el modelo 1.5B (ocupa menos VRAM que el 7B).
- Para 7B usa CPU (no consume VRAM), aunque es lento.

**`ModuleNotFoundError: vibevoice`**
El entorno no está activo o no se instaló el proyecto:
```powershell
.venv\Scripts\Activate.ps1
pip install -e .
```

**Error de autenticación al descargar modelos**
Configura `HUGGINGFACE_HUB_TOKEN` antes del paso 6 y descarga los modelos de nuevo.

**Modo offline**
Con `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE = "1"`) el modelo se
carga desde la caché local sin conexión.
