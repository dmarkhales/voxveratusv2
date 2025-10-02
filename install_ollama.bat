@echo off
echo Installing missing ollama module...
call venv_v2\Scripts\activate.bat
pip install ollama
echo Ollama installed successfully!
pause
