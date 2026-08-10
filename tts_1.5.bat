@echo off
rem tts_1.5.bat - TTS con VibeVoice-1.5B y voz "abby"
rem Uso: tts_1.5.bat [archivo.txt]
rem Sin archivo, escribe el texto y presiona Ctrl+Z + Enter.
setlocal
set "MODEL=vibevoice/VibeVoice-1.5B"
set "SPEAKER=abby"
set "VOICE_PATH=%~dp0demo\voices\es-abby-woman.wav"
call "%~dp0_tts_common.bat" %*
exit /b %ERRORLEVEL%
