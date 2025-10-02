# VoxVeratus v2 - Enterprise Audio Analysis System

🎯 **Enterprise-grade audio analysis system achieving 58-second processing for 167-second audio files**

## Quick Start

```bash
# Activate environment
cd Y:\voxveratusv2
venv_v2\Scripts\activate

# Install dependencies
pip install torch torchaudio faster-whisper speechbrain transformers ollama librosa soundfile tokenizers scikit-learn backoff

# Start Ollama server
ollama serve

# Pull required model
ollama pull llama3:8b

# Run analysis
python test_enterprise.py
```

## Features

- ✅ **GPU-Accelerated Transcription** (Faster-Whisper large-v3)
- ✅ **Speaker Diarization** (SpeechBrain + K-means clustering)
- ✅ **Sentiment Analysis** (DistilBERT per speaker/segment)
- ✅ **AI Summarization** (T5-small with proper tokenization)
- ✅ **Action Item Extraction** (Llama3:8b via Ollama)
- ✅ **Real-time Analytics** (Word counts, contribution %, sentiment distribution)
- ✅ **Enterprise Logging** (File + console with timestamps)
- ✅ **Portable Deployment** (JSON configuration, cache management)

## Performance

| Metric | Value |
|--------|-------|
| **Processing Time** | 58.62s (for 167s audio) |
| **Target Achievement** | ✅ Within 30-60s goal |
| **GPU Acceleration** | RTX 4060 + cuDNN 9.1.0 |
| **Accuracy** | Enterprise-grade with analytics |

## System Requirements

- Windows 10/11
- NVIDIA GPU (RTX series recommended)
- CUDA 12.1+ with cuDNN 9.1.0
- 16GB+ RAM
- 10GB+ free storage

## File Structure

```
voxveratusv2/
├── voxveratus_engine_v2_enterprise.py  # Main enterprise engine
├── test_enterprise.py                  # Test script
├── voxveratus_config.json             # Configuration
├── PROJECT_LOG.md                     # Development history
└── README.md                          # This file
```

## Configuration

Edit `voxveratus_config.json`:
```json
{
  "cache_dir": "Y:\\VoxVeratusCache",
  "summarization_model": "t5-small",
  "extraction_model": "llama3:8b",
  "language": "en"
}
```

## Output Example

```json
{
  "status": "success",
  "processing_time": 58.62,
  "results": {
    "transcript": "Full conversation text...",
    "diarized_segments": [...],
    "key_points": "AI-generated summary...",
    "action_items": [{"owner": "John", "action": "Complete project"}]
  },
  "analytics": {
    "total_words": 384,
    "unique_speakers": 2,
    "sentiment_distribution": {"positive": 15, "negative": 10}
  }
}
```

## Development Status

🚀 **Enterprise-ready** with ongoing optimization for disk space management.

See [PROJECT_LOG.md](PROJECT_LOG.md) for complete development history.
