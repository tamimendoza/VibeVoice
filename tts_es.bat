@echo off
rem tts_es.bat - TTS con VibeVoice-7B y voz "gustavo"
rem Uso: tts_es.bat [archivo.txt]
rem Sin archivo, escribe el texto y presiona Ctrl+Z + Enter.
setlocal
set "MODEL=vibevoice/VibeVoice-7B"
set "SPEAKER=gustavo"
set "VOICE_PATH=%~dp0demo\voices\es-gustavo-man.wav"
call "%~dp0_tts_common.bat" %*
exit /b %ERRORLEVEL%
