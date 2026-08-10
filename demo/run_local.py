"""
VibeVoice Local Runner - Optimized for 4GB VRAM (RTX 3050 Laptop)

Automatically selects the best loading strategy based on your GPU:
  - 0.5B streaming: GPU (bfloat16) - fast real-time TTS, ~2.7 GB VRAM
  - 1.5B: GPU (8-bit quantization) - good quality, ~3.1 GB VRAM
  - 7B: CPU (bfloat16) - highest quality, slower

Usage:
  python demo/run_local.py --model microsoft/VibeVoice-Realtime-0.5B --txt "Hello world" --speaker_name Emma
  python demo/run_local.py --model vibevoice/VibeVoice-1.5B --txt "Speaker 1: Hello world"
  python demo/run_local.py --model vibevoice/VibeVoice-7B --txt "Speaker 1: Hello world"
"""

import argparse
import os
import torch
from transformers import BitsAndBytesConfig

HF_TOKEN = os.environ.get("HUGGINGFACE_HUB_TOKEN", None)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_streaming_model(model_path):
    """Load the 0.5B streaming model on GPU with bfloat16."""
    from vibevoice.modular.modeling_vibevoice_streaming_inference import VibeVoiceStreamingForConditionalGenerationInference
    from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor

    processor = VibeVoiceStreamingProcessor.from_pretrained(model_path, token=HF_TOKEN)
    model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        token=HF_TOKEN,
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)
    return model, processor, "cuda"


def load_15b_model(model_path):
    """Load the 1.5B model on GPU with 8-bit quantization (fits in 4GB VRAM)."""
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    processor = VibeVoiceProcessor.from_pretrained(model_path, token=HF_TOKEN)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
        max_memory={0: "3.5GB", "cpu": "20GB"},
        attn_implementation="sdpa",
        token=HF_TOKEN,
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)
    return model, processor, "cuda"


def load_7b_model(model_path):
    """Load the 7B model on CPU with bfloat16 (too large for 4GB VRAM)."""
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    processor = VibeVoiceProcessor.from_pretrained(model_path, token=HF_TOKEN)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
        token=HF_TOKEN,
    )
    model.eval()
    model.set_ddpm_inference_steps(num_steps=10)
    return model, processor, "cpu"


def main():
    parser = argparse.ArgumentParser(description="VibeVoice Local Runner (4GB VRAM optimized)")
    parser.add_argument("--model", type=str, required=True,
                        choices=["microsoft/VibeVoice-Realtime-0.5B",
                                 "vibevoice/VibeVoice-1.5B",
                                 "vibevoice/VibeVoice-7B"],
                        help="Model to use")
    parser.add_argument("--txt", type=str, default=None,
                        help="Text to synthesize (single speaker)")
    parser.add_argument("--txt_path", type=str, default=None,
                        help="Path to txt file with Speaker X: format")
    parser.add_argument("--speaker_name", type=str, default="Emma",
                        help="Speaker name for streaming model (Emma, Carter, Mike, etc.)")
    parser.add_argument("--speaker_names", type=str, nargs="+", default=["Alice"],
                        help="Speaker names for 1.5B/7B models")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Output directory")
    parser.add_argument("--cpu_only", action="store_true",
                        help="Force CPU mode (for 7B model)")
    parser.add_argument("--cfg_scale", type=float, default=1.5,
                        help="CFG scale")
    parser.add_argument("--ddpm_steps", type=int, default=5,
                        help="DDPM inference steps (streaming model)")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Max new tokens (default: auto)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device()
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Select loading strategy based on model
    if "Realtime" in args.model or "0.5B" in args.model:
        print(f"\nLoading {args.model} on GPU (bfloat16)...")
        model, processor, model_device = load_streaming_model(args.model)
        print(f"Loaded! VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        _run_streaming(model, processor, args, model_device)
    elif "1.5B" in args.model:
        if device == "cuda":
            print(f"\nLoading {args.model} on GPU (8-bit quantization)...")
            model, processor, model_device = load_15b_model(args.model)
            print(f"Loaded! VRAM used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        else:
            print(f"\nLoading {args.model} on CPU (bfloat16)...")
            model, processor, model_device = load_7b_model(args.model)
        _run_standard(model, processor, args, model_device)
    elif "7B" in args.model:
        print(f"\nLoading {args.model} on CPU (bfloat16)...")
        model, processor, model_device = load_7b_model(args.model)
        print("Loaded!")
        _run_standard(model, processor, args, model_device)


def _run_streaming(model, processor, args, device):
    """Run inference for the streaming 0.5B model."""
    import time

    if args.txt_path:
        with open(args.txt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
    elif args.txt:
        text = args.txt
    else:
        text = "Hello, this is VibeVoice streaming model test."

    # Load voice preset
    voices_dir = os.path.join(os.path.dirname(__file__), "voices/streaming_model")
    voice_files = [f for f in os.listdir(voices_dir) if f.endswith(".pt")]
    voice_map = {f.split("-")[-1].split("_")[0]: os.path.join(voices_dir, f) for f in voice_files}
    speaker_key = args.speaker_name
    if speaker_key not in voice_map:
        speaker_key = list(voice_map.keys())[0]
        print(f"Speaker '{args.speaker_name}' not found, using '{speaker_key}'")

    voice_path = voice_map[speaker_key]
    print(f"Using voice: {os.path.basename(voice_path)}")
    cached_prompt = torch.load(voice_path, map_location=device, weights_only=False)

    inputs = processor.process_input_with_cached_prompt(
        text=text,
        cached_prompt=cached_prompt,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(device)

    model.set_ddpm_inference_steps(num_steps=args.ddpm_steps)
    print(f"\nGenerating with cfg_scale={args.cfg_scale}, ddpm_steps={args.ddpm_steps}...")
    start = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        cfg_scale=args.cfg_scale,
        tokenizer=processor.tokenizer,
        generation_config={"do_sample": False},
        verbose=True,
        all_prefilled_outputs=cached_prompt,
    )
    elapsed = time.time() - start

    output_path = os.path.join(args.output_dir, f"streaming_output.wav")
    processor.save_audio(outputs.speech_outputs[0], output_path=output_path)
    print(f"\nDone! Generated in {elapsed:.2f}s")
    print(f"Output saved to: {output_path}")


def _run_standard(model, processor, args, device):
    """Run inference for the 1.5B/7B models."""
    import time

    if args.txt_path:
        with open(args.txt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
    elif args.txt:
        text = args.txt
    else:
        text = "Speaker 1: Hello, this is VibeVoice test."

    # Map speaker names to voice files
    voices_dir = os.path.join(os.path.dirname(__file__), "voices")
    voice_files = [f for f in os.listdir(voices_dir) if f.endswith(".wav")]
    voice_map = {}
    for f in voice_files:
        name = os.path.splitext(f)[0].split("-")[-1].split("_")[0]
        voice_map[name] = os.path.join(voices_dir, f)

    speaker_names = args.speaker_names if isinstance(args.speaker_names, list) else [args.speaker_names]
    voice_samples = []
    for name in speaker_names:
        if name in voice_map:
            voice_samples.append(voice_map[name])
        else:
            default = list(voice_map.values())[0]
            print(f"Speaker '{name}' not found, using default: {os.path.basename(default)}")
            voice_samples.append(default)

    inputs = processor(
        text=[text],
        voice_samples=[voice_samples],
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(device)

    print(f"\nGenerating with cfg_scale={args.cfg_scale}...")
    start = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        cfg_scale=args.cfg_scale,
        tokenizer=processor.tokenizer,
        generation_config={"do_sample": False},
        verbose=True,
        is_prefill=len(voice_samples) > 0,
    )
    elapsed = time.time() - start

    output_path = os.path.join(args.output_dir, f"output.wav")
    processor.save_audio(outputs.speech_outputs[0], output_path=output_path)
    print(f"\nDone! Generated in {elapsed:.2f}s")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
