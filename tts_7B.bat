@echo off
rem tts_7B.bat - TTS con VibeVoice-7B y voz "abby"
rem Uso: tts_7B.bat [archivo.txt]
rem Sin archivo, escribe el texto y presiona Ctrl+Z + Enter.
setlocal
set "MODEL=vibevoice/VibeVoice-7B"
set "SPEAKER=abby"
set "VOICE_PATH=%~dp0demo\voices\es-abby-woman.wav"
call "%~dp0_tts_common.bat" %*
exit /b %ERRORLEVEL%
