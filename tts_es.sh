#!/bin/bash
# TTS en español con VibeVoice - Ejecuta a demanda
# Uso: ./tts_es.sh ruta/al/archivo.txt
# Si no pasas un archivo, usa el texto desde stdin.
# Requiere: modelos descargados localmente (ver LOCAL_SETUP.md)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- Configuración ---
PYTHON=".venv/bin/python"
# default model – can change to any available hub model such as VibeVoice-7B or VibeVoice-1.5B
MODEL="vibevoice/VibeVoice-7B"
SPEAKER="gustavo"
OUTPUT_DIR="./outputs"
CFG_SCALE="${CFG_SCALE:-1.3}"
DDPM_STEPS="${DDPM_STEPS:-10}"

mkdir -p "$OUTPUT_DIR"

# --- Función de generación ---
run_tts() {
    local text="$1"
    local txt_name
    txt_name="$(echo "$text" | head -c 50 | tr -d '\n' | tr ' ' '_')"
    local output_file="${OUTPUT_DIR}/${txt_name}.wav"

    echo "Generando voz en español..."
    echo "  Modelo: $MODEL"
    echo "  Speaker: $SPEAKER"
    echo "  Salida: $output_file"
    echo ""

    HF_HUB_OFFLINE=1 "$PYTHON" -c "
import torch, os, sys
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

device = 'cpu'
dtype = torch.float16 if device == 'cuda' else torch.float32

processor = VibeVoiceProcessor.from_pretrained('$MODEL')
model = VibeVoiceForConditionalGenerationInference.from_pretrained(
    '$MODEL',
    torch_dtype=dtype,
    
    attn_implementation='sdpa',
)
model.to(device).eval()
model.set_ddpm_inference_steps(num_steps=$DDPM_STEPS)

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
    cfg_scale=$CFG_SCALE,
    tokenizer=processor.tokenizer,
    generation_config={'do_sample': False},
    is_prefill=True,
    verbose=True,
)

processor.save_audio(outputs.speech_outputs[0], output_path=sys.argv[2])
print(f'Audio guardado en: {sys.argv[2]}')
" "$text" "$output_file"
}

# --- Main ---
if [[ $# -ge 1 ]]; then
    TXT_PATH="$1"
    if [[ ! -f "$TXT_PATH" ]]; then
        echo "Error: archivo no encontrado: $TXT_PATH"
        exit 1
    fi
    TEXT="$(cat "$TXT_PATH")"
else
    echo "Ingresa el texto (Ctrl+D para finalizar):"
    TEXT="$(cat)"
fi

if [[ -z "$TEXT" ]]; then
    echo "Error: no se proporcionó texto."
    exit 1
fi

run_tts "$TEXT"
