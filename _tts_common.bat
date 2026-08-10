@echo off
rem ============================================================
rem  _tts_common.bat - Núcleo compartido de TTS (uso interno)
rem  Es invocado por tts_es.bat / tts_1.5.bat / tts_7B.bat.
rem  Espera definidas: MODEL, SPEAKER, VOICE_PATH
rem ============================================================
setlocal EnableExtensions

cd /d "%~dp0"

if not defined PYTHON set "PYTHON=.venv\Scripts\python.exe"
if not defined OUTPUT_DIR set "OUTPUT_DIR=outputs"
if not defined CFG_SCALE set "CFG_SCALE=1.3"
if not defined DDPM_STEPS set "DDPM_STEPS=10"

set "HF_HUB_OFFLINE=1"

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

rem ---- texto de entrada: archivo o stdin (Ctrl+Z + Enter) ----
set "TXTFILE=%~1"
if "%TXTFILE%"=="" (
    echo Escribe el texto y presiona Ctrl+Z y luego Enter para finalizar:
    more > "%TEMP%\tts_input.txt"
    set "TXTFILE=%TEMP%\tts_input.txt"
)
if not exist "%TXTFILE%" (
    echo Error: archivo no encontrado: %TXTFILE%
    exit /b 1
)

echo Generando voz en espanol...
echo   Modelo:  %MODEL%
echo   Speaker: %SPEAKER%
echo   Voz:     %VOICE_PATH%
echo   Salida:  %OUTPUT_DIR%\
echo.

rem ---- crear script python temporal ----
set "PYFILE=%TEMP%\tts_run_%RANDOM%.py"
call :write_py "%PYFILE%"

"%PYTHON%" "%PYFILE%" "%TXTFILE%" "%OUTPUT_DIR%"
set "RC=%ERRORLEVEL%"

del "%PYFILE%" >nul 2>&1
exit /b %RC%

:write_py
>  "%~1" echo import torch, os, sys
>> "%~1" echo from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
>> "%~1" echo from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
>> "%~1" echo.
>> "%~1" echo device = 'cpu'
>> "%~1" echo dtype = torch.float32
>> "%~1" echo.
>> "%~1" echo processor = VibeVoiceProcessor.from_pretrained(os.environ['MODEL'])
>> "%~1" echo model = VibeVoiceForConditionalGenerationInference.from_pretrained(
>> "%~1" echo     os.environ['MODEL'],
>> "%~1" echo     torch_dtype=dtype,
>> "%~1" echo     attn_implementation='sdpa',
>> "%~1" echo )
>> "%~1" echo model.to(device).eval()
>> "%~1" echo model.set_ddpm_inference_steps(num_steps=int(os.environ['DDPM_STEPS']))
>> "%~1" echo.
>> "%~1" echo voice_path = os.environ['VOICE_PATH']
>> "%~1" echo if not os.path.exists(voice_path):
>> "%~1" echo     print('Error: voz no encontrada en ' + voice_path)
>> "%~1" echo     sys.exit(1)
>> "%~1" echo.
>> "%~1" echo text = open(sys.argv[1], encoding='utf-8').read()
>> "%~1" echo if not text.strip():
>> "%~1" echo     print('Error: archivo de texto vacio.')
>> "%~1" echo     sys.exit(1)
>> "%~1" echo.
>> "%~1" echo short = text.encode('utf-8', 'ignore')[:50].decode('utf-8', 'ignore')
>> "%~1" echo short = short.replace('\n', ' ').replace(' ', '_')
>> "%~1" echo out = os.path.join(sys.argv[2], short + '.wav')
>> "%~1" echo.
>> "%~1" echo inputs = processor(
>> "%~1" echo     text=['Speaker 1: ' + text],
>> "%~1" echo     voice_samples=[[voice_path]],
>> "%~1" echo     padding=True,
>> "%~1" echo     return_tensors='pt',
>> "%~1" echo     return_attention_mask=True,
>> "%~1" echo )
>> "%~1" echo for k, v in inputs.items():
>> "%~1" echo     if torch.is_tensor(v):
>> "%~1" echo         inputs[k] = v.to(device)
>> "%~1" echo.
>> "%~1" echo outputs = model.generate(
>> "%~1" echo     **inputs,
>> "%~1" echo     cfg_scale=float(os.environ['CFG_SCALE']),
>> "%~1" echo     tokenizer=processor.tokenizer,
>> "%~1" echo     generation_config={'do_sample': False},
>> "%~1" echo     is_prefill=True,
>> "%~1" echo     verbose=True,
>> "%~1" echo )
>> "%~1" echo processor.save_audio(outputs.speech_outputs[0], output_path=out)
>> "%~1" echo print('Audio guardado en: ' + out)
>> "%~1" echo.
exit /b 0
