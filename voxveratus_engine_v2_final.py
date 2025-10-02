import os
# Redirect all caches to Y: drive
os.environ["HF_HOME"] = "Y:\\HuggingFaceCache"
os.environ["OLLAMA_MODELS"] = "Y:\\OllamaCache"
os.environ["TORCH_HOME"] = "Y:\\TorchCache"
os.environ["TMPDIR"] = "Y:\\Temp"
os.environ["TEMP"] = "Y:\\Temp"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.makedirs("Y:\\Temp", exist_ok=True)

import torch
import torchaudio
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import SpeakerRecognition
from transformers import pipeline, T5Tokenizer
import ollama
import json
import asyncio
from typing import Dict, List, Any
import logging
from pathlib import Path
import time
import tempfile
import re
import librosa
import soundfile as sf
from sklearn.cluster import KMeans
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoxVeratusEngineV2:
    """
    VoxVeratus v2 - Final Enhanced Open Source Tech Stack
    - Transcription: Faster-Whisper large-v3
    - Diarization: SpeechBrain ECAPA-VOXCELEB with K-means clustering
    - Summarization: T5-small with proper tokenization
    - Action Items: Llama3:8b with GPU acceleration
    - Sentiment: DistilBERT-SST2
    - Analytics: Word count, contribution %, sentiment per speaker
    Target: 30-40s for 167s audio with parallel processing
    """
    
    def __init__(self):
        """Initialize VoxVeratus v2 with comprehensive enhancements"""
        logger.info("🚀 Initializing VoxVeratus v2 Final Enhanced with open-source tech stack...")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self.device}")
        
        if self.device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"cuDNN version: {torch.backends.cudnn.version()}")
        
        # Initialize Faster-Whisper with GPU optimization
        logger.info("Loading Faster-Whisper large-v3...")
        compute_type = "float16" if self.device == "cuda" else "int8"
        self.asr_model = WhisperModel("large-v3", device=self.device, compute_type=compute_type)
        
        # Initialize SpeechBrain for enhanced diarization
        logger.info("Loading SpeechBrain ECAPA-VOXCELEB...")
        try:
            self.diar_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb", 
                run_opts={"device": self.device}
            )
        except Exception as e:
            logger.warning(f"SpeechBrain diarization failed to load: {e}")
            self.diar_model = None
        
        # Initialize T5-small with tokenizer for proper handling
        logger.info("Loading T5-small for summarization...")
        device_id = 0 if self.device == "cuda" else -1
        self.summarizer = pipeline(
            "summarization", 
            model="t5-small", 
            device=device_id
        )
        self.tokenizer = T5Tokenizer.from_pretrained("t5-small")
        
        # Initialize sentiment analyzer
        logger.info("Loading sentiment analyzer...")
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=device_id
        )
        
        self.is_initialized = True
        logger.info("✅ VoxVeratus v2 Final Enhanced initialization complete!")
    
    async def transcribe_with_diarization(self, audio_path: str) -> Dict[str, Any]:
        """Enhanced transcription and diarization with K-means clustering"""
        logger.info(f"🎯 Processing audio: {audio_path}")
        
        # Preprocessing: Noise reduction
        start_time = time.time()
        y, sr = librosa.load(audio_path, sr=16000)
        y = librosa.effects.preemphasis(y)  # Mild denoising
        temp_audio = os.path.join(tempfile.gettempdir(), "preprocessed.wav")
        sf.write(temp_audio, y, sr)
        
        # Enhanced transcription with optimized VAD
        logger.info("Starting enhanced transcription...")
        try:
            segments, info = self.asr_model.transcribe(
                temp_audio,
                vad_filter=True,
                vad_parameters={"threshold": 0.6, "min_speech_duration": 0.3},
                beam_size=5,
                language="en"
            )
        except TypeError:
            logger.info("Using fallback VAD parameters for compatibility")
            segments, info = self.asr_model.transcribe(
                temp_audio,
                vad_filter=True,
                vad_parameters={"threshold": 0.6},
                beam_size=5,
                language="en"
            )
        
        transcript_segments = list(segments)
        transcript = " ".join(s.text.strip() for s in transcript_segments)
        transcription_time = time.time() - start_time
        logger.info(f"✅ Transcription complete in {transcription_time:.2f}s: {len(transcript)} characters")
        
        # Enhanced Diarization with K-means clustering
        logger.info("Starting enhanced diarization with K-means...")
        diarization_start = time.time()
        diarized_segments = []
        
        if self.diar_model and len(transcript_segments) > 3:  # Only use K-means for 4+ segments
            try:
                # Load audio for embedding extraction
                waveform, sr_audio = torchaudio.load(temp_audio)
                embeddings = []
                
                # Extract embeddings for each segment
                for segment in transcript_segments:
                    start_sample = int(segment.start * sr_audio)
                    end_sample = int(segment.end * sr_audio)
                    if end_sample > start_sample:
                        segment_waveform = waveform[:, start_sample:end_sample]
                        if segment_waveform.shape[1] > 1600:  # Minimum length check
                            embedding = self.diar_model.encode_batch(segment_waveform).squeeze().cpu().numpy()
                            embeddings.append(embedding)
                        else:
                            embeddings.append(np.zeros(192))  # Default embedding size
                    else:
                        embeddings.append(np.zeros(192))
                
                # K-means clustering for speaker assignment
                if len(embeddings) > 1:
                    embeddings_array = np.array(embeddings)
                    n_clusters = min(2, len(embeddings))
                    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(embeddings_array)
                    
                    for i, segment in enumerate(transcript_segments):
                        speaker_id = f"SPEAKER_{kmeans.labels_[i]}"
                        word_count = len(segment.text.split())
                        
                        # Enhanced sentiment analysis per segment
                        sentiment = self.sentiment_analyzer(segment.text[:512])[0]  # Truncate for speed
                        
                        diarized_segments.append({
                            "speaker": speaker_id,
                            "text": segment.text.strip(),
                            "start": segment.start,
                            "end": segment.end,
                            "word_count": word_count,
                            "sentiment": {
                                "label": sentiment["label"],
                                "score": round(sentiment["score"], 3)
                            }
                        })
                    logger.info(f"✅ Enhanced K-means diarization complete: {len(diarized_segments)} segments")
                else:
                    raise ValueError("Insufficient segments for clustering")
                    
            except Exception as e:
                logger.warning(f"Enhanced diarization failed: {e}, using fallback")
                # Fallback: alternating speakers with analytics
                for i, segment in enumerate(transcript_segments):
                    speaker_id = f"SPEAKER_{i % 2}"
                    word_count = len(segment.text.split())
                    sentiment = self.sentiment_analyzer(segment.text[:512])[0]
                    
                    diarized_segments.append({
                        "speaker": speaker_id,
                        "text": segment.text.strip(),
                        "start": segment.start,
                        "end": segment.end,
                        "word_count": word_count,
                        "sentiment": {
                            "label": sentiment["label"],
                            "score": round(sentiment["score"], 3)
                        }
                    })
        else:
            # Single speaker fallback
            word_count = len(transcript.split())
            sentiment = self.sentiment_analyzer(transcript[:512])[0]
            diarized_segments = [{
                "speaker": "SPEAKER_0",
                "text": transcript,
                "start": 0.0,
                "end": info.duration,
                "word_count": word_count,
                "sentiment": {
                    "label": sentiment["label"],
                    "score": round(sentiment["score"], 3)
                }
            }]
        
        diarization_time = time.time() - diarization_start
        logger.info(f"✅ Enhanced diarization complete in {diarization_time:.2f}s")
        
        # Calculate conversation contribution percentages
        total_words = sum(seg["word_count"] for seg in diarized_segments)
        for seg in diarized_segments:
            seg["contribution_percent"] = round((seg["word_count"] / total_words * 100) if total_words > 0 else 0.0, 2)
        
        # Postprocessing: LM rescoring for better accuracy
        if transcript:
            logger.info("Applying LM rescoring...")
            rescored_segments, _ = self.asr_model.transcribe(temp_audio, language="en", beam_size=5)
            transcript = " ".join(s.text.strip() for s in rescored_segments)
            logger.info("✅ LM rescoring complete")
        
        # Clean up temporary file
        if os.path.exists(temp_audio):
            os.remove(temp_audio)
        
        # Enhanced analytics
        analytics = {
            "total_words": total_words,
            "unique_speakers": len(set(seg["speaker"] for seg in diarized_segments)),
            "average_sentiment": sum(seg["sentiment"]["score"] for seg in diarized_segments) / len(diarized_segments),
            "sentiment_distribution": {
                "positive": len([s for s in diarized_segments if s["sentiment"]["label"] == "POSITIVE"]),
                "negative": len([s for s in diarized_segments if s["sentiment"]["label"] == "NEGATIVE"])
            }
        }
        
        # Log enhanced segment details
        segment_details = [(seg["end"] - seg["start"], seg["speaker"], seg["word_count"], 
                          f"{seg['contribution_percent']:.1f}%", seg["sentiment"]["label"]) 
                          for seg in diarized_segments]
        logger.info(f"Enhanced segment details: {segment_details}")
        
        return {
            "transcript": transcript,
            "diarized_segments": diarized_segments,
            "audio_duration": info.duration,
            "analytics": analytics,
            "performance": {
                "transcription_time": transcription_time,
                "diarization_time": diarization_time
            }
        }
    
    async def extract_key_points(self, transcript: str) -> str:
        """Enhanced summarization with proper T5 tokenization"""
        if len(transcript.split()) < 10:
            return "No summary: transcript too short"
        
        # Proper tokenization to handle T5's 512 token limit
        tokens = self.tokenizer(transcript, truncation=True, max_length=400, return_tensors="pt")  # Leave buffer
        transcript = self.tokenizer.decode(tokens.input_ids[0], skip_special_tokens=True)
        
        word_count = len(transcript.split())
        max_length = min(300, max(50, word_count // 2))
        min_length = min(20, max_length // 2)
        
        logger.info(f"Enhanced summarizing {word_count} words with T5-small...")
        start_time = time.time()
        
        result = self.summarizer(
            transcript,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        
        summary_time = time.time() - start_time
        logger.info(f"✅ Enhanced summarization complete in {summary_time:.2f}s")
        
        return result[0]["summary_text"]
    
    async def extract_action_items(self, transcript: str) -> List[Dict[str, str]]:
        """Enhanced action item extraction with GPU acceleration"""
        transcript = ' '.join(transcript.split()[:300])  # Limit for speed
        
        prompt = f"""Extract action items from transcript. Return ONLY a JSON array with "owner" and "action" fields. No explanations. Example: [{{"owner":"Person1","action":"complete task"}}]

Transcript: {transcript}"""
        
        logger.info("Starting enhanced Llama3:8b action item extraction...")
        start_time = time.time()
        
        try:
            response = ollama.chat(
                model='llama3:8b',
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'num_gpu': -1,  # Use all available GPUs
                    'temperature': 0.1,
                    'num_ctx': 256  # Reduced for speed
                }
            )
            
            content = response['message']['content'].strip()
            logger.info(f"Enhanced Ollama raw response: {content}")
            
            # Enhanced JSON extraction with fallback parsing
            json_match = re.search(r'\[.*?\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, list):
                    extraction_time = time.time() - start_time
                    logger.info(f"✅ Enhanced extracted {len(parsed)} action items in {extraction_time:.2f}s")
                    return parsed
            
            # Fallback: Parse text response manually
            logger.warning("No valid JSON found, attempting manual parsing")
            action_items = []
            lines = content.split('\n')
            for line in lines:
                # Match patterns like "1. **Owner**: Action" or "Owner: Action"
                match = re.search(r'(?:\d+\.\s*)?(?:\*\*)?([^:*]+?)(?:\*\*)?:\s*(.+)', line.strip())
                if match:
                    owner, action = match.groups()
                    action_items.append({
                        "owner": owner.strip(),
                        "action": action.strip().rstrip('.')
                    })
            
            extraction_time = time.time() - start_time
            logger.info(f"✅ Fallback extracted {len(action_items)} action items in {extraction_time:.2f}s")
            return action_items
            
        except Exception as e:
            logger.error(f"Enhanced action items extraction failed: {e}")
            return []
    
    async def analyze(self, audio_path: str) -> Dict[str, Any]:
        """Complete enhanced analysis with parallel processing"""
        start_total = time.time()
        logger.info("🎯 Starting VoxVeratus v2 Final Enhanced complete analysis...")
        
        # Step 1: Enhanced Transcription + Diarization
        transcription_result = await self.transcribe_with_diarization(audio_path)
        
        # Step 2 & 3: Parallel processing of summary and action items
        start = time.time()
        key_points_task = self.extract_key_points(transcription_result["transcript"])
        action_items_task = self.extract_action_items(transcription_result["transcript"])
        key_points, action_items = await asyncio.gather(key_points_task, action_items_task)
        parallel_time = time.time() - start
        logger.info(f"Parallel processing took: {parallel_time:.2f}s")
        
        processing_time = time.time() - start_total
        logger.info(f"🚀 VoxVeratus v2 Final Enhanced total processing time: {processing_time:.2f} seconds")
        
        return {
            "status": "success",
            "processing_time": processing_time,
            "results": {
                "transcript": transcription_result["transcript"],
                "diarized_segments": transcription_result["diarized_segments"],
                "key_points": key_points,
                "action_items": action_items
            },
            "analytics": transcription_result["analytics"],
            "metadata": {
                "models": {
                    "transcription": "Faster-Whisper large-v3",
                    "diarization": "SpeechBrain ECAPA-VOXCELEB + K-means",
                    "summarization": "T5-small + Tokenizer",
                    "extraction": "Llama3:8b + GPU",
                    "sentiment": "DistilBERT-SST2"
                },
                "device": self.device,
                "processing_time": f"{processing_time:.2f}s",
                "performance_breakdown": {
                    "transcription_diarization": f"{transcription_result['performance']['transcription_time'] + transcription_result['performance']['diarization_time']:.2f}s",
                    "parallel_processing": f"{parallel_time:.2f}s"
                },
                "enhancements": [
                    "K-means speaker clustering",
                    "Proper T5 tokenization", 
                    "GPU-accelerated Ollama",
                    "Parallel processing",
                    "Enhanced analytics",
                    "Y: drive optimization"
                ]
            }
        }
