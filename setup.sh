#!/usr/bin/env bash
# setup.sh – Instalador completo de VibeVoice (Linux/macOS)
# --------------------------------------------------------------------
# Crea el entorno virtual, instala dependencias (torch CPU o CUDA) y
# descarga los modelos y tokenizadores necesarios para el TTS.
#
# Uso:
#   ./setup.sh                         # autodetecta CPU/CUDA y descarga modelos
#   ./setup.sh --cpu                   # fuerza instalación de torch para CPU
#   ./setup.sh --cuda                  # fuerza instalación de torch CUDA 12.1
#   ./setup.sh --no-models             # no descarga modelos
#   ./setup.sh --models "a/model,b/model"  # lista custom de modelos
#   HUGGINGFACE_HUB_TOKEN=tu_token ./setup.sh
#
# Requisitos: Python 3.9+, y opcionalmente GPU NVIDIA con driver 560.x+

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

## ---- configuración ----
VENV_DIR=".venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PY="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"
TORCH_CHOICE="auto"          # auto | cpu | cuda
WITH_MODELS=1
TOKEN="${HUGGINGFACE_HUB_TOKEN:-}"

# modelos por defecto (los que usan tts_es.sh / tts_1.5.sh / tts_7B.sh)
DEFAULT_MODELS=(
    "vibevoice/VibeVoice-1.5B"
    "vibevoice/VibeVoice-7B"
)
# tokenizadores Qwen (dependencia de los modelos)
QWEN_TOKENIZERS=(
    "Qwen/Qwen2.5-0.5B"
    "Qwen/Qwen2.5-1.5B"
    "Qwen/Qwen2.5-7B"
)

## ---- ayuda ----
usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

## ---- argumentos ----
MODELS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu) TORCH_CHOICE="cpu" ;;
        --cuda) TORCH_CHOICE="cuda" ;;
        --no-models) WITH_MODELS=0 ;;
        --models)
            shift
            IFS=',' read -r -a MODELS <<< "$1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: opción desconocida: $1" >&2
            usage
            exit 1
            ;;
    esac
    shift
done
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=("${DEFAULT_MODELS[@]}")

## ---- utilidades ----
info() { echo ">> $*"; }
err()  { echo "Error: $*" >&2; }

has_nvidia_gpu() {
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

check_python() {
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        err "no se encontró '$PYTHON_BIN'. Instala Python 3.9+ y vuelve a intentarlo."
        exit 1
    fi
    "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || {
        err "se requiere Python 3.9 o superior."
        exit 1
    }
    "$PYTHON_BIN" --version
}

## ---- paso 1: entorno virtual ----
info "Paso 1/4 – Creando entorno virtual en ./$VENV_DIR"
if [[ ! -d "$VENV_DIR" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"$PIP" install --upgrade pip >/dev/null

## ---- paso 2: torch + dependencias ----
install_torch() {
    local choice="$1"
    if [[ "$choice" == "auto" ]]; then
        if has_nvidia_gpu; then
            choice="cuda"
        elif [[ "$(uname -s)" == "Darwin" ]]; then
            choice="mac"
        else
            choice="cpu"
        fi
    fi

    case "$choice" in
        cuda)
            info "GPU NVIDIA detectada – instalando torch CUDA 12.1..."
            "$PIP" install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
            ;;
        mac)
            info "macOS detectado – instalando torch para Apple Silicon/CPU..."
            "$PIP" install torch
            ;;
        cpu)
            info "Instalando torch para CPU..."
            "$PIP" install torch --index-url https://download.pytorch.org/whl/cpu
            ;;
    esac
}

info "Paso 2/4 – Instalando torch ($TORCH_CHOICE)"
install_torch "$TORCH_CHOICE"

info "Instalando dependencias del proyecto (pip install -e .)"
"$PIP" install -e .

info "Instalando bitsandbytes (cuantización 8-bit)"
"$PIP" install bitsandbytes

## ---- paso 3: modelos ----
download_snapshot() {
    local repo="$1"
    local token="${2:-}"
    local patterns="${3:-}"
    "$PY" - "$repo" "$token" "$patterns" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
token = sys.argv[2] or None
patterns = sys.argv[3].split(',') if sys.argv[3] else None
print(f"Descargando {repo} ...")
snapshot_download(repo_id=repo, repo_type='model', token=token, allow_patterns=patterns)
print(f"Listo: {repo}")
PY
}

if [[ "$WITH_MODELS" -eq 1 ]]; then
    info "Paso 3/4 – Descargando modelos y tokenizadores"
    if [[ -z "$TOKEN" ]]; then
        echo "    ⚠  Algunos modelos requieren autenticación en Hugging Face."
        echo "       Establece tu token con: HUGGINGFACE_HUB_TOKEN=tu_token ./setup.sh"
        echo "       (Si fallan, vuelve a ejecutarlo con el token configurado.)"
    fi
    for m in "${MODELS[@]}"; do
        download_snapshot "$m" "$TOKEN"
    done
    for t in "${QWEN_TOKENIZERS[@]}"; do
        download_snapshot "$t" "$TOKEN" "tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,special_tokens_map.json,added_tokens.json,chat_template.jinja"
    done
else
    info "Paso 3/4 – Descarga de modelos omitida (--no-models)"
fi

## ---- paso 4: verificación ----
info "Paso 4/4 – Verificando instalación"
"$PY" -c "import torch, transformers; print('  torch', torch.__version__, '| transformers', transformers.__version__)"
if has_nvidia_gpu; then
    "$PY" -c "import torch; print('  CUDA disponible:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
fi

echo
echo "✅ Instalación completada."
echo
echo "Generar voz desde un archivo de texto:"
echo "  ./tts_1.5.sh ruta/al/texto.txt"
echo "  ./tts_7B.sh  ruta/al/texto.txt"
echo "  ./tts_es.sh  ruta/al/texto.txt   # modelo 7B, voz 'gustavo'"
echo
echo "Sin archivo, pega el texto interactivamente (Ctrl+D para finalizar)."
echo "Las voces en español disponibles: es-abby-woman (abby) y es-gustavo-man (gustavo)."
