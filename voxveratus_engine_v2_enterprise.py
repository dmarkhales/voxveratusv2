import os
import sys
import json
import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Any
import torch
import torchaudio
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import SpeakerRecognition
from transformers import pipeline, AutoTokenizer
import ollama
import re
import tempfile
import librosa
import soundfile as sf
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import backoff
import argparse
import unittest
import shutil
import time

# Configure portable paths
APP_NAME = "VoxVeratus"
CONFIG_FILE = "voxveratus_config.json"
DEFAULT_CACHE_DIR = Path(os.getenv("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_NAME
os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = str(DEFAULT_CACHE_DIR / "HuggingFaceCache")
os.environ["OLLAMA_MODELS"] = str(DEFAULT_CACHE_DIR / "OllamaCache")
os.environ["TORCH_HOME"] = str(DEFAULT_CACHE_DIR / "TorchCache")
os.environ["TMPDIR"] = str(DEFAULT_CACHE_DIR / "Temp")
os.environ["TEMP"] = str(DEFAULT_CACHE_DIR / "Temp")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"  # Disable symlinks for Windows compatibility
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

# Configure logging to both console and file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(str(DEFAULT_CACHE_DIR / "voxveratus.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class VoxVeratusEngineV2:
    """
    VoxVeratus v2 - Portable Enterprise Audio Analyzer
    - Transcription: Faster-Whisper distil-large-v3
    - Diarization: SpeechBrain ECAPA-VOXCELEB with dynamic K-means
    - Summarization: T5-small with proper tokenization
    - Action Items: Llama3:8b with GPU acceleration
    - Sentiment: DistilBERT-SST2
    - Target: 40-50s for 167s audio, portable across Windows systems
    """
    
    def __init__(self, config_path: str = CONFIG_FILE, summarization_model: str = "knkarthick/MEETING-SUMMARY-BART-LARGE-XSUM-SAMSUM-DIALOGSUM-AMI", extraction_model: str = "llama3:8b"):
        """Initialize engine with portable config and hardware detection"""
        logger.info("🚀 Initializing VoxVeratus v2 Enterprise for portable use...")
        
        # Load or create config
        self.config = self._load_config(config_path)
        cache_dir_raw = self.config.get("cache_dir", DEFAULT_CACHE_DIR)
        # Expand environment variables in cache path
        cache_dir_expanded = os.path.expandvars(str(cache_dir_raw))
        self.cache_dir = Path(cache_dir_expanded)
        os.environ["HF_HOME"] = str(self.cache_dir / "HuggingFaceCache")
        os.environ["OLLAMA_MODELS"] = str(self.cache_dir / "OllamaCache")
        os.environ["TORCH_HOME"] = str(self.cache_dir / "TorchCache")
        os.environ["TMPDIR"] = str(self.cache_dir / "Temp")
        os.environ["TEMP"] = str(self.cache_dir / "Temp")
        os.makedirs(self.cache_dir / "Temp", exist_ok=True)
        
        # Hardware detection
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self.device}")
        
        if self.device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"cuDNN version: {torch.backends.cudnn.version()}")
        
        # Check disk space
        total, used, free = shutil.disk_usage(self.cache_dir)
        if free < 5 * 1024**3:  # Less than 5GB free
            logger.warning(f"Low disk space on {self.cache_dir}: {free / 1024**3:.2f}GB free. Consider changing cache_dir.")
        
        # Initialize models
        logger.info("Loading Faster-Whisper large-v3...")
        compute_type = "float16" if self.device == "cuda" else "int8"
        try:
            self.asr_model = WhisperModel("large-v3", device=self.device, compute_type=compute_type)
        except Exception as e:
            logger.error(f"Failed to load Faster-Whisper: {e}. Attempting fallback...")
            self.asr_model = WhisperModel("base", device=self.device, compute_type=compute_type)
        
        logger.info("Loading SpeechBrain ECAPA-VOXCELEB...")
        try:
            # Fix Windows symlink issues with SpeechBrain
            import speechbrain.utils.fetching
            
            # Monkey patch to force COPY strategy (avoids Windows symlink permission issues)
            original_link_with_strategy = speechbrain.utils.fetching.link_with_strategy
            def patched_link_with_strategy(src, dst, strategy):
                return original_link_with_strategy(src, dst, speechbrain.utils.fetching.LocalStrategy.COPY)
            speechbrain.utils.fetching.link_with_strategy = patched_link_with_strategy
            
            self.diar_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(self.cache_dir / "SpeechBrainCache"),
                run_opts={"device": self.device}
            )
        except Exception as e:
            logger.warning(f"SpeechBrain diarization failed to load: {e}")
            self.diar_model = None
        
        logger.info("Loading meeting-tuned BART for summarization...")
        device_id = 0 if self.device == "cuda" else -1
        try:
            self.summarizer = pipeline(
                "summarization",
                model=summarization_model,  # Meeting-tuned BART
                device=device_id
            )
            logger.info("✅ Meeting-tuned BART loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load meeting BART: {e}. Falling back to bart-large-cnn.")
            try:
                self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=device_id)
            except Exception as e2:
                logger.error(f"BART fallback failed: {e2}. Using t5-small.")
                self.summarizer = pipeline("summarization", model="t5-small", device=device_id)
                self.tokenizer = AutoTokenizer.from_pretrained("t5-small")
        
        logger.info("Loading sentiment analyzer...")
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=device_id
        )
        
        self.extraction_model = extraction_model
        logger.info(f"Using {extraction_model} for action item extraction. Ensure Ollama is running.")
        self.is_initialized = True
        logger.info("✅ VoxVeratus v2 Enterprise initialization complete!")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load or create configuration file"""
        config_path = Path(config_path)
        default_config = {
            "cache_dir": str(DEFAULT_CACHE_DIR),
            "summarization_model": "t5-small",
            "extraction_model": "llama3:8b",
            "language": "en",
            "verbosity": "verbose"  # concise, verbose, ultra
        }
        try:
            if config_path.exists():
                with open(config_path, "r") as f:
                    config = json.load(f)
                logger.info(f"Loaded config from {config_path}")
                return {**default_config, **config}
            else:
                with open(config_path, "w") as f:
                    json.dump(default_config, f, indent=2)
                logger.info(f"Created default config at {config_path}")
                return default_config
        except Exception as e:
            logger.warning(f"Failed to load config: {e}. Using default config.")
            return default_config
    
    async def transcribe_with_diarization(self, audio_path: str) -> Dict[str, Any]:
        """Enhanced transcription and diarization with dynamic K-means clustering"""
        logger.info(f"🎯 Processing audio: {audio_path}")
        audio_path = Path(audio_path)
        if not audio_path.exists():
            logger.error(f"Audio file not found: {audio_path}")
            return {"status": "error", "message": "Audio file not found"}
        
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
                language=self.config.get("language", "en")
            )
        except TypeError:
            logger.info("Using fallback VAD parameters for compatibility")
            segments, info = self.asr_model.transcribe(
                temp_audio,
                vad_filter=True,
                vad_parameters={"threshold": 0.6},
                beam_size=5,
                language=self.config.get("language", "en")
            )
        
        transcript_segments = list(segments)
        transcript = " ".join(s.text.strip() for s in transcript_segments)
        transcription_time = time.time() - start_time
        logger.info(f"✅ Transcription complete in {transcription_time:.2f}s: {len(transcript)} characters")
        
        # Enhanced Diarization with dynamic K-means
        logger.info("Starting enhanced diarization with dynamic K-means...")
        diarization_start = time.time()
        diarized_segments = []
        
        if self.diar_model and len(transcript_segments) > 3:
            try:
                waveform, sr_audio = torchaudio.load(temp_audio)
                embeddings = []
                valid_segments = []
                
                for segment in transcript_segments:
                    start_sample = int(segment.start * sr_audio)
                    end_sample = int(segment.end * sr_audio)
                    if end_sample - start_sample >= 1600:
                        segment_waveform = waveform[:, start_sample:end_sample]
                        embedding = self.diar_model.encode_batch(segment_waveform).squeeze().cpu().numpy()
                        embeddings.append(embedding)
                        valid_segments.append(segment)
                    else:
                        embeddings.append(np.zeros(192))
                        valid_segments.append(segment)
                
                if len(embeddings) > 1:
                    embeddings_array = np.array(embeddings)
                    max_clusters = min(5, len(embeddings))
                    best_n_clusters = 2
                    best_silhouette = -1
                    
                    for n_clusters in range(2, max_clusters + 1):
                        if len(embeddings) >= n_clusters:
                            kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(embeddings_array)
                            if n_clusters > 1:
                                score = silhouette_score(embeddings_array, kmeans.labels_)
                                if score > best_silhouette:
                                    best_silhouette = score
                                    best_n_clusters = n_clusters
                    
                    kmeans = KMeans(n_clusters=best_n_clusters, random_state=0, n_init=10).fit(embeddings_array)
                    
                    for i, segment in enumerate(valid_segments):
                        speaker_id = f"SPEAKER_{kmeans.labels_[i]}"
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
                    logger.info(f"✅ Enhanced K-means diarization complete: {len(diarized_segments)} segments, {best_n_clusters} speakers")
                else:
                    raise ValueError("Insufficient segments for clustering")
                    
            except Exception as e:
                logger.warning(f"Enhanced diarization failed: {e}, using fallback")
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
        
        total_words = sum(seg["word_count"] for seg in diarized_segments)
        for seg in diarized_segments:
            seg["contribution_percent"] = round((seg["word_count"] / total_words * 100) if total_words > 0 else 0.0, 2)
        
        # Skip LM rescoring for speed optimization
        # if transcript:
        #     logger.info("Applying LM rescoring...")
        #     rescored_segments, _ = self.asr_model.transcribe(temp_audio, language=self.config.get("language", "en"), beam_size=5)
        #     transcript = " ".join(s.text.strip() for s in rescored_segments)
        #     logger.info("✅ LM rescoring complete")
        
        if os.path.exists(temp_audio):
            os.remove(temp_audio)
        
        analytics = {
            "total_words": total_words,
            "unique_speakers": len(set(seg["speaker"] for seg in diarized_segments)),
            "average_sentiment": sum(seg["sentiment"]["score"] for seg in diarized_segments) / len(diarized_segments),
            "sentiment_distribution": {
                "positive": len([s for s in diarized_segments if s["sentiment"]["label"] == "POSITIVE"]),
                "negative": len([s for s in diarized_segments if s["sentiment"]["label"] == "NEGATIVE"])
            }
        }
        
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
    
    async def extract_key_points(self, transcript: str, verbosity: str = "verbose") -> str:
        """Domain-agnostic abstractive summary: Adaptive length/depth"""
        word_count = len(transcript.split())
        if word_count < 100:
            return "Brief exchange: " + re.sub(r'\s+', ' ', transcript).strip() + "."
        
        transcript = re.sub(r'\s+', ' ', transcript).strip()[:3500]  # Buffer for ultra
        
        # Scale by verbosity
        if verbosity == "concise":
            max_words = 100
            structure = "Single paragraph: Core flow and outcomes."
        elif verbosity == "verbose":
            max_words = 250
            structure = "- Overview: Scene/themes.\n- Key Exchanges: 3-4 highlights.\n- Outcomes: Decisions/inferences."
        else:  # ultra
            max_words = 450
            structure = "- Overview: Full arc.\n- Themes: 4-6 bullets.\n- Risks/Opps: Deductions.\n- Next Steps: 3+ insights."
        
        prompt = f"""You are a versatile meeting summarizer for ANY business/topic (tech, sales, strategy, casual—adapt seamlessly). Paraphrase the ENTIRE transcript into an abstractive summary ({max_words} words max)—no quotes, infer implications/themes. Ground in text; be insightful/neutral.

{structure}

Transcript ({word_count} words, any domain): {transcript}

Output ONLY the structured summary—no extras."""

        logger.info(f"Starting versatile summary (verbosity: {verbosity}, {word_count} words)...")
        start_time = time.time()
        
        try:
            import ollama
            response = ollama.chat(
                model=self.extraction_model,
                messages=[{'role': 'user', 'content': prompt}],
                options={'num_gpu': -1, 'temperature': 0.4, 'num_ctx': 8192}  # Room for ultra
            )
            
            summary = response['message']['content'].strip()
            summary = re.sub(r'\n+', '\n', summary).strip()  # Clean lines
            
            summary_time = time.time() - start_time
            logger.info(f"✅ Summary: {len(summary.split())} words in {summary_time:.2f}s")
            return summary
            
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return transcript[:250].strip() + "..."
        """Chunked summarization for long transcripts"""
        logger.info(f"Enhanced summarizing {len(transcript.split())} words...")
        start_time = time.time()
        
        if len(transcript.split()) < 50:  # Skip if too short
            return transcript[:200] + "..."
        
        try:
            # Chunk into ~500-word sections (BART max ~1024 tokens)
            words = transcript.split()
            chunks = [' '.join(words[i:i+500]) for i in range(0, len(words), 500)]
            summaries = []
            
            logger.info(f"Processing {len(chunks)} chunks for comprehensive summary...")
            
            for i, chunk in enumerate(chunks):
                logger.info(f"Summarizing chunk {i+1}/{len(chunks)} ({len(chunk.split())} words)...")
                try:
                    result = self.summarizer(
                        chunk,
                        max_length=120,  # Tighter for meeting focus
                        min_length=40,
                        do_sample=False,
                        truncation=True
                    )
                    summaries.append(f"Section {i+1}: {result[0]['summary_text']}")
                except Exception as e:
                    logger.warning(f"Chunk {i+1} summarization failed: {e}")
                    summaries.append(chunk[:120] + "...")
            
            # Fuse chunks for coherent summary
            fused = ' '.join(summaries)
            logger.info(f"Fusing {len(summaries)} sections for final summary...")
            
            # Final abstractive pass for meeting coherence
            final_result = self.summarizer(
                fused,
                max_length=200,  # Concise meeting summary
                min_length=80,
                do_sample=False,
                truncation=True
            )
            final_summary = final_result[0]["summary_text"]
            
            # Post-process: Clean meeting artifacts
            import re
            final_summary = re.sub(r'^\w+:\s*"', '', final_summary)  # Remove speaker quotes
            final_summary = re.sub(r'\s+', ' ', final_summary).strip()  # Normalize spacing
            
            summary_time = time.time() - start_time
            logger.info(f"✅ Enhanced summarization complete in {summary_time:.2f}s")
            return final_summary
            
        except Exception as e:
            logger.error(f"Enhanced summarization failed: {e}")
            # Fallback to simple truncation
            return transcript[:500] + "..."
    
    @backoff.on_exception(backoff.expo, Exception, max_tries=3, max_time=30)
    async def extract_action_items(self, transcript: str, verbosity: str = "verbose") -> List[Dict[str, str]]:
        """Universal extraction: Any domain, scaled exhaustiveness"""
        transcript = re.sub(r'\s+', ' ', transcript).strip()
        word_count = len(transcript.split())
        
        # Scale target count
        if verbosity == "concise":
            target_min = 1
            max_items = 3
        elif verbosity == "verbose":
            target_min = 3
            max_items = 8
        else:
            target_min = 5
            max_items = 15
        
        prompt = f"""You are a universal action extractor for ALL meetings/transcripts (business, creative, tech, sales—extract without bias). Scan ENTIRE text for EVERY task/request/follow-up. For shorts, infer boldly; aim for {target_min}-{max_items} items.

RULES:
- Owner: Exact/implied (e.g., 'Jonathan', 'Team').
- Action: Actionable phrase (e.g., 'Draft thesis on program impacts').
- Due: Stated or null.
- Format: STRICT JSON array: [{{"owner": "...", "action": "...", "due": "..." or null}}]

EXAMPLES (diverse domains):
- Tech: "Jonathan asks Mark to write a master thesis on takeaways." → [{{"owner": "Mark", "action": "Draft master's thesis on program takeaways", "due": null}}]
- Sales: "Team needs to follow up with client by Friday." → [{{"owner": "Team", "action": "Follow up with client", "due": "Friday"}}]
- Strategy: "Clarissa to review Q3 goals next week." → [{{"owner": "Clarissa", "action": "Review Q3 goals", "due": "next week"}}]
- Creative: "Brainstorm session—assign ideation to designers." → [{{"owner": "Designers", "action": "Ideate new concepts", "due": null}}]

Transcript ({word_count} words, any theme): {transcript}

Output ONLY the JSON array."""

        logger.info(f"Universal extraction (verbosity: {verbosity}, {word_count} words)...")
        start_time = time.time()
        
        try:
            response = ollama.chat(
                model=self.extraction_model,
                messages=[{'role': 'user', 'content': prompt}],
                options={'num_gpu': -1, 'temperature': 0.05, 'num_ctx': 8192}
            )
            
            content = response['message']['content'].strip()
            logger.info(f"Response preview: {content[:150]}...")
            
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, list):
                    # Filter + boost if low
                    valid_items = [item for item in parsed if item.get('owner', '').lower() != 'none' and len(item.get('action', '')) > 5]
                    if len(valid_items) < target_min and word_count < 500:
                        boost_prompt = f"{prompt}\n\nShort/lean—extract {target_min} implied actions (requests as tasks)."
                        boost_response = ollama.chat(
                            model=self.extraction_model, 
                            messages=[{'role': 'user', 'content': boost_prompt}], 
                            options={'temperature': 0.05, 'num_ctx': 8192}
                        )
                        boost_content = boost_response['message']['content'].strip()
                        boost_json = re.search(r'\[.*\]', boost_content, re.DOTALL)
                        if boost_json:
                            boost_parsed = json.loads(boost_json.group(0))
                            if isinstance(boost_parsed, list):
                                for item in boost_parsed:
                                    if (item.get('owner', '').lower() != 'none' and len(item.get('action', '')) > 5 and
                                        f"{item['owner']}-{item['action']}" not in {f"{v['owner']}-{v['action']}" for v in valid_items}):
                                        valid_items.append(item)
                    
                    extraction_time = time.time() - start_time
                    logger.info(f"✅ {len(valid_items)} actions in {extraction_time:.2f}s")
                    return valid_items[:max_items]
            
            # Fallback: Domain-agnostic regex
            logger.warning("JSON failed; universal scan")
            action_items = []
            patterns = [
                r'(\w+(?:\s+\w+)?)\s+(?:asks|proposes|needs|will|to|should|assigns)\s+(.+?)(?:\s+(?:by|for|on|at|next)\s+(.+?))?(?=\.|,|$)',
                r'(?:I|we|team)\s+(?:ask|propose|need to|will|assign)\s+(.+?)(?:\s+(?:by|for|on|at|next)\s+(.+?))?(?=\.|,|$)'
            ]
            for pattern in patterns:
                matches = re.finditer(pattern, transcript, re.IGNORECASE)
                for match in matches:
                    groups = [g.strip().rstrip('.').rstrip(',') for g in match.groups() if g]
                    if len(groups) >= 2:
                        owner = groups[0] if len(groups) > 2 else 'Team'
                        action = groups[1].capitalize()
                        due = groups[2] if len(groups) > 2 else None
                        if len(action) > 8:
                            action_items.append({"owner": owner, "action": action, "due": due})
            
            # Dedupe
            seen = set()
            unique = [item for item in action_items if f"{item['owner']}-{item['action']}" not in seen and not seen.add(f"{item['owner']}-{item['action']}")]
            
            extraction_time = time.time() - start_time
            logger.info(f"✅ Fallback: {len(unique)} actions in {extraction_time:.2f}s")
            return unique[:max_items]
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return []
        """Exhaustive, grounded extraction: Full transcript scan with structured format"""
        # Clean & feed full (Llama3 handles ~5000 tokens)
        transcript = re.sub(r'\s+', ' ', transcript).strip()
        
        prompt = f"""You are an exhaustive meeting action item extractor for real estate/property discussions. Scan the ENTIRE transcript and pull EVERY explicit/implied task, follow-up, decision, or responsibility. Ignore chit-chat or non-actions.

CRITICAL RULES:
- Extract 5-10 items minimum if content exists—be thorough, no omissions.
- Owner: Exact name from transcript (e.g., 'Mike', 'Sandy and Eddie', 'Team' if unclear).
- Action: Specific, actionable phrase (e.g., 'Schedule walkthrough' not 'talk about unit').
- Due: Exact deadline if stated (e.g., 'next week', 'end of month') or null.
- Format: STRICT JSON array of objects: [{{"owner": "...", "action": "...", "due": "..." or null}}]
- If truly zero actions: Empty array []—but that's rare.
- Ground ONLY in transcript—no inventions or external knowledge.

EXAMPLES (real estate/meeting style):
- Transcript: "Mike has a walkthrough of their unit scheduled for next week." → [{{"owner": "Mike", "action": "Conduct unit walkthrough", "due": "next week"}}]
- Transcript: "Sandy and Eddie are renewing their lease at the end of the year." → [{{"owner": "Sandy and Eddie", "action": "Renew lease", "due": "end of year"}}]
- Transcript: "I will reach out to them and get that figured out right away." → [{{"owner": "Melody", "action": "Clarify folio responsibilities", "due": "right away"}}]
- Transcript: "The water bill from Hazleton is due next month." → [{{"owner": "Team", "action": "Pay Hazleton water bill", "due": "next month"}}]
- Transcript: "Chubbuck is moving out at the end of the month." → [{{"owner": "Chubbuck", "action": "Vacate unit", "due": "end of month"}}]
- Transcript: "There is a vacancy in Hawthorne that is not coming up in Zillow." → [{{"owner": "Team", "action": "Update Hawthorne vacancy listing on Zillow", "due": null}}]

Transcript: {transcript}

Output ONLY the JSON array—no explanations, no extras."""

        logger.info(f"Starting exhaustive {self.extraction_model} extraction...")
        start_time = time.time()
        
        try:
            response = ollama.chat(
                model=self.extraction_model,
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'num_gpu': -1,
                    'temperature': 0.05,  # Ultra-low for fidelity
                    'num_ctx': 4096  # Full coverage
                }
            )
            
            content = response['message']['content'].strip()
            logger.info(f"Ollama response preview: {content[:150]}...")
            
            # Strict JSON extraction
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, list):
                    # Validate & filter: No 'None' owners, actions >10 chars, dedupe
                    valid_items = []
                    seen = set()
                    for item in parsed:
                        owner = item.get('owner', '').strip()
                        action = item.get('action', '').strip()
                        due = item.get('due', None)
                        if (owner.lower() != 'none' and len(action) > 10 and 
                            f"{owner}-{action}" not in seen):
                            seen.add(f"{owner}-{action}")
                            valid_items.append({"owner": owner, "action": action, "due": due})
                    
                    # If <4, re-prompt for more (exhaustive mode)
                    if len(valid_items) < 4 and len(transcript.split()) > 500:
                        logger.info("Low items detected—re-prompting for exhaustiveness")
                        re_prompt = f"{prompt}\n\nMissed some? Re-scan for ALL implied tasks (e.g., updates, payments, clarifications)."
                        re_response = ollama.chat(
                            model=self.extraction_model, 
                            messages=[{'role': 'user', 'content': re_prompt}], 
                            options={'temperature': 0.05, 'num_ctx': 4096}
                        )
                        re_content = re_response['message']['content'].strip()
                        re_json_match = re.search(r'\[.*\]', re_content, re.DOTALL)
                        if re_json_match:
                            re_parsed = json.loads(re_json_match.group(0))
                            if isinstance(re_parsed, list):
                                for item in re_parsed:
                                    owner = item.get('owner', '').strip()
                                    action = item.get('action', '').strip()
                                    due = item.get('due', None)
                                    if (owner.lower() != 'none' and len(action) > 10 and 
                                        f"{owner}-{action}" not in seen):
                                        seen.add(f"{owner}-{action}")
                                        valid_items.append({"owner": owner, "action": action, "due": due})
                    
                    extraction_time = time.time() - start_time
                    logger.info(f"✅ Exhaustive extraction: {len(valid_items)} valid items in {extraction_time:.2f}s")
                    return valid_items[:10]  # Cap at 10 for sanity
            
            # Bulletproof fallback: Direct transcript scan with enhanced patterns
            logger.warning("JSON failed; direct transcript scan")
            action_items = []
            # Patterns for real estate/meetings: Owner + verb + object + optional due
            patterns = [
                r'(\w+(?:\s+\w+)?)\s+(?:has|will|is to|needs to|should)\s+(.+?)(?:\s+(?:by|for|on|at|next)\s+(.+?))?(?=\.|,|$|;)',
                r'(?:I|we|team)\s+(?:will|to|need to)\s+(.+?)(?:\s+(?:by|for|on|at|next)\s+(.+?))?(?=\.|,|$|;)',  # Implied owner
                r'(\w+(?:\s+\w+)?)\s+(?:moving|renewing|updating|paying|clarifying|fixing)\s+(.+?)(?:\s+(?:by|for|on|at|next)\s+(.+?))?(?=\.|,|$|;)'  # Domain-specific
            ]
            for pattern in patterns:
                matches = re.finditer(pattern, transcript, re.IGNORECASE | re.DOTALL)
                for match in matches:
                    groups = [g.strip().rstrip('.').rstrip(',') for g in match.groups() if g]
                    if len(groups) >= 2:
                        owner = groups[0] if len(groups) > 2 else 'Team'
                        action = groups[1].capitalize()
                        due = groups[2] if len(groups) > 2 else None
                        if len(action) > 8:
                            action_items.append({"owner": owner, "action": action, "due": due})
            
            # Dedupe & sort by appearance
            seen = set()
            unique = []
            for item in action_items:
                key = f"{item['owner']}-{item['action']}"
                if key not in seen:
                    seen.add(key)
                    unique.append(item)
            unique.sort(key=lambda x: transcript.lower().find(x['action'].lower()))  # Chronological-ish
            
            extraction_time = time.time() - start_time
            logger.info(f"✅ Fallback: {len(unique)} unique actions in {extraction_time:.2f}s")
            return unique[:10]
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return []
    
    async def analyze(self, audio_file: str) -> Dict[str, Any]:
        
        prompt = f"""Extract action items from transcript. Return ONLY a JSON array with "owner" and "action" fields. No explanations. Example: [{{"owner":"Person1","action":"complete task"}}]

Transcript: {transcript}"""
        
        logger.info(f"Starting enhanced {self.extraction_model} action item extraction...")
        start_time = time.time()
        
        try:
            response = ollama.chat(
                model=self.extraction_model,
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'num_gpu': -1,
                    'temperature': 0.1,
                    'num_ctx': 256
                }
            )
            
            content = response['message']['content'].strip()
            logger.info(f"Enhanced Ollama raw response: {content}")
            
            json_match = re.search(r'\[.*?\]', content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, list):
                    extraction_time = time.time() - start_time
                    logger.info(f"✅ Enhanced extracted {len(parsed)} action items in {extraction_time:.2f}s")
                    return parsed
            
            logger.warning("No valid JSON found, attempting manual parsing")
            action_items = []
            lines = content.split('\n')
            for line in lines:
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
        logger.info("🎯 Starting VoxVeratus v2 Enterprise complete analysis...")
        
        transcription_result = await self.transcribe_with_diarization(audio_path)
        if transcription_result.get("status") == "error":
            return transcription_result
        
        start = time.time()
        key_points_task = self.extract_key_points(transcription_result["transcript"], verbosity=self.config.get("verbosity", "verbose"))
        action_items_task = self.extract_action_items(transcription_result["transcript"], verbosity=self.config.get("verbosity", "verbose"))
        key_points, action_items = await asyncio.gather(key_points_task, action_items_task)
        parallel_time = time.time() - start
        logger.info(f"Parallel processing took: {parallel_time:.2f}s")
        
        processing_time = time.time() - start_total
        logger.info(f"🚀 VoxVeratus v2 Enterprise total processing time: {processing_time:.2f} seconds")
        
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
                    "diarization": "SpeechBrain ECAPA-VOXCELEB + Dynamic K-means",
                    "summarization": "T5-small + Tokenizer",
                    "extraction": f"{self.extraction_model} + GPU",
                    "sentiment": "DistilBERT-SST2"
                },
                "device": self.device,
                "processing_time": f"{processing_time:.2f}s",
                "performance_breakdown": {
                    "transcription_diarization": f"{transcription_result['performance']['transcription_time'] + transcription_result['performance']['diarization_time']:.2f}s",
                    "parallel_processing": f"{parallel_time:.2f}s"
                },
                "enhancements": [
                    "Dynamic K-means speaker clustering",
                    "Portable cache management", 
                    "GPU/CPU dynamic fallback",
                    "Ollama retries with backoff",
                    "Memory and disk checks",
                    "Configurable models",
                    "Multi-language support",
                    "Enterprise logging"
                ]
            }
        }
