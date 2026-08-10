#!/usr/bin/env bash
# tts_1.5.sh – Generación de voz con el modelo 1.5 B
# --------------------------------------------------------------------
# Usa CPU o GPU según esté disponible.
# Si prefieres GPU, cambia `device='cpu'` a `device='cuda'` y añade
# `torch_dtype=torch.float16` para aprovechar cuda.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

## ---- configuración ----
MODEL="vibevoice/VibeVoice-1.5B"          # modelo de 1.5 B
SPEAKER="abby"                         # voz a usar
VOICE_PATH="./demo/voices/es-abby-woman.wav"
OUTPUT_NAME="voz-abby"
OUTPUT_DIR="./outputs"
OUTPUT_NAME="${OUTPUT_NAME:-}"  # nombre de archivo de salida (sin extensión); vacío = derivado del texto
CFG_SCALE="${CFG_SCALE:-1.3}"              # escala cfg
DDPM_STEPS="${DDPM_STEPS:-10}"             # pasos de DDPM
PYTHON="${PYTHON:-./.venv/bin/python}"
DEVICE="${DEVICE:-auto}"  # auto: GPU si tiene ≥4 GiB, si no CPU (fp32)

mkdir -p "$OUTPUT_DIR"

## ---- ejecución de TTS ----
run_tts() {
    local text="$1"
    local short=${OUTPUT_NAME:-$(echo "$text" | head -c50 | tr -d '\n' | tr ' ' '_' )}
    local out="${OUTPUT_DIR}/${short}.wav"

    echo "Generando voz en español..."
    echo "  Modelo: $MODEL"
    echo "  Speaker: $SPEAKER"
    echo "  Voz: $VOICE_PATH"
    echo "  Salida: $out"
    echo

    MODEL="$MODEL" DDPM_STEPS="$DDPM_STEPS" CFG_SCALE="$CFG_SCALE" DEVICE="$DEVICE" \
    VOICE_PATH="$VOICE_PATH" \
    HF_HUB_OFFLINE=1 "$PYTHON" - "$text" "$out" <<'PY'
import os, sys, torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

device = os.environ['DEVICE']
if device == 'auto':
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 4 * 1024**3:
        device = 'cuda'
    else:
        device = 'cpu'
print(f'  Device: {device}')
dtype = torch.float16 if device == 'cuda' else torch.float32

processor = VibeVoiceProcessor.from_pretrained(os.environ['MODEL'])
# device_map='auto' breaks on the 0-dim buffers (speech_bias_factor/scaling_factor)
# in transformers 4.51.3, so load on CPU then move.
model = VibeVoiceForConditionalGenerationInference.from_pretrained(
    os.environ['MODEL'],
    torch_dtype=dtype,
    device_map='cpu',
    attn_implementation='sdpa',
)
model.to(device).eval()
model.set_ddpm_inference_steps(num_steps=int(os.environ['DDPM_STEPS']))

voice_path = os.environ['VOICE_PATH']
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
    cfg_scale=float(os.environ['CFG_SCALE']),
    tokenizer=processor.tokenizer,
    generation_config={'do_sample': False},
    is_prefill=True,
    verbose=True,
)
processor.save_audio(outputs.speech_outputs[0], output_path=sys.argv[2])
print(f'Audio guardado en: {sys.argv[2]}')
PY
}

## ---- main ----
if [[ $# -ge 1 ]]; then
    TXT_PATH="$1"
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
