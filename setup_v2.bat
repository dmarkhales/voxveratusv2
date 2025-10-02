@echo off
echo ========================================
echo VoxVeratus v2 Setup - Open Source Stack
echo Target: 30-60s processing for 167s audio
echo ========================================

REM Create virtual environment
echo Creating Python virtual environment...
python -m venv venv_v2
call venv_v2\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install PyTorch with CUDA support
echo Installing PyTorch with CUDA 12.1...
pip install torch==2.3.0+cu121 torchaudio==2.3.0+cu121 --index-url https://download.pytorch.org/whl/cu121

REM Install open-source models
echo Installing Faster-Whisper...
pip install faster-whisper==1.0.2

echo Installing SpeechBrain...
pip install speechbrain==1.0.0

echo Installing Transformers...
pip install transformers==4.40.2

REM Install audio processing
echo Installing audio processing libraries...
pip install librosa==0.10.2 soundfile==0.13.1

REM Install utilities
echo Installing utilities...
pip install numpy==1.26.4

echo ========================================
echo VoxVeratus v2 Setup Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Ensure Ollama is running: ollama serve
echo 2. Pull Llama3:8b model: ollama pull llama3:8b
echo 3. Copy test audio file to this directory
echo 4. Run test: python test_voxveratus_v2.py
echo.
echo Expected performance: 30-60s for 167s audio
echo ========================================

pause
