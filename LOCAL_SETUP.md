# VibeVoice Local Setup - 4GB VRAM (RTX 3050)

Guía completa para instalar y ejecutar VibeVoice localmente con una GPU de 4GB VRAM (como RTX 3050 Laptop).

## Requisitos

- GPU NVIDIA con 4GB VRAM (RTX 3050 o similar)
- Driver NVIDIA 560.x o superior (CUDA 12.6)
- Python 3.10+
- 24GB+ de RAM del sistema

## Paso 1: Crear entorno virtual e instalar dependencias

```bash
cd /home/tmendoza/Workspace/clona-voz/VibeVoice

# Crear entorno virtual
python3 -m venv .venv

# Activar
source .venv/bin/activate  # Linux/macOS
# o .venv\Scripts\activate  # Windows

# Instalar dependencias del proyecto
pip install -e .

# Instalar torch con CUDA 12.1 (compatible con driver 560.x)
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# Instalar bitsandbytes para 8-bit quantization
pip install bitsandbytes
```

## Paso 2: Descargar modelos localmente

```bash
# Asegúrate de tener tu token de HuggingFace
export HUGGINGFACE_HUB_TOKEN="tu_token_aqui"

# Descargar los 3 modelos
python -c "
from huggingface_hub import snapshot_download
import os
token = os.environ.get('HUGGINGFACE_HUB_TOKEN')
for model_id in ['microsoft/VibeVoice-Realtime-0.5B', 'vibevoice/VibeVoice-1.5B', 'vibevoice/VibeVoice-7B']:
    print(f'Descargando {model_id}...')
    snapshot_download(repo_id=model_id, repo_type='model', token=token)
    print(f'Listo: {model_id}')
"

# Descargar tokenizadores de Qwen (dependencia de los modelos)
python -c "
from huggingface_hub import snapshot_download
import os
token = os.environ.get('HUGGINGFACE_HUB_TOKEN')
for model_id in ['Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-7B']:
    print(f'Descargando tokenizer {model_id}...')
    snapshot_download(
        repo_id=model_id, repo_type='model', token=token,
        allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'added_tokens.json', 'chat_template.jinja']
    )
    print(f'Listo: {model_id}')
"
```

## Paso 3: Comandos para ejecutar

### Opción A: Script helper (recomendado)

```bash
cd /home/tmendoza/Workspace/clona-voz/VibeVoice

# Streaming 0.5B en GPU (más rápido, ~2.7 GB VRAM)
HF_HUB_OFFLINE=1 .venv/bin/python demo/run_local.py \
    --model microsoft/VibeVoice-Realtime-0.5B \
    --txt "Hello, this is a test." \
    --speaker_name Emma

# 1.5B en GPU con 8-bit (3.1 GB VRAM)
HF_HUB_OFFLINE=1 .venv/bin/python demo/run_local.py \
    --model vibevoice/VibeVoice-1.5B \
    --txt "Speaker 1: Hello, this is a test." \
    --speaker_names Alice

# 7B en CPU (muy lento, ~75s por texto corto)
HF_HUB_OFFLINE=1 .venv/bin/python demo/run_local.py \
    --model vibevoice/VibeVoice-7B \
    --txt "Speaker 1: Hello, this is a test." \
    --speaker_names Alice
```

### Opción B: Scripts de demo originales

```bash
# Streaming 0.5B (usa GPU automáticamente)
HF_HUB_OFFLINE=1 .venv/bin/python demo/streaming_inference_from_file.py \
    --model_path microsoft/VibeVoice-Realtime-0.5B \
    --txt_path demo/text_examples/1p_vibevoice.txt \
    --speaker_name Emma

# 1.5B con 8-bit quantization (modifica el script o usa run_local.py)
# El script original no soporta 8-bit, usa run_local.py en su lugar

# 7B en CPU
HF_HUB_OFFLINE=1 .venv/bin/python demo/inference_from_file.py \
    --model_path vibevoice/VibeVoice-7B \
    --txt_path demo/text_examples/1p_abs.txt \
    --speaker_names Alice \
    --device cpu
```

### Opción C: Gradio demo web

```bash
# 1.5B con 8-bit quantization (3.1 GB VRAM)
HF_HUB_OFFLINE=1 .venv/bin/python demo/gradio_demo.py \
    --model_path vibevoice/VibeVoice-1.5B \
    --device cuda \
    --load_in_8bit \
    --max_memory "3.5GB"

# 7B en CPU (lento pero funciona)
HF_HUB_OFFLINE=1 .venv/bin/python demo/gradio_demo.py \
    --model_path vibevoice/VibeVoice-7B \
    --device cpu

# 1.5B sin 8-bit (requiere 12GB+ VRAM, no funciona con 4GB)
# Usa --load_in_8bit para 4GB VRAM
```

## Voces disponibles

### Streaming model (0.5B)
- Carter, Davis, Emma, Frank, Grace, Mike, Samuel
- Ubicación: `demo/voices/streaming_model/`

### Modelos 1.5B / 7B
- Alice, Carter, Frank, Maya, Mary, Samuel, Anchen, Bowen, Xinran
- Ubicación: `demo/voices/`

## Solución de problemas

### CUDA no disponible
Si ves `CUDA available: False`, instala la versión correcta de torch:
```bash
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

### Error de memoria GPU (OOM)
- Para 1.5B: Usa `--load_in_8bit` (reduce a 3.1 GB VRAM)
- Para 7B: Usa `--device cpu` (no usa VRAM)

### Error flash_attention_2 no instalado
El script cae automáticamente a SDPA. Si no, instala:
```bash
pip install flash-attn --no-build-isolation
```

### Modo offline
Usa `HF_HUB_OFFLINE=1` para forzar el uso de la caché local sin internet.
