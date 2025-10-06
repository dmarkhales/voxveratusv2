#!/usr/bin/env python3
"""
Audio Converter Utility
Converts audio files to optimal WAV format for VoxVeratus analysis
"""

import subprocess
import os
from pathlib import Path

def convert_to_optimal_wav(input_file):
    """
    Convert audio file to optimal WAV format for speech analysis
    Returns path to converted file or original if already optimal
    """
    input_path = Path(input_file)
    
    # If already WAV, check if it's optimal format
    if input_path.suffix.lower() == '.wav':
        return str(input_path)
    
    # Create output path
    output_path = input_path.parent / f"{input_path.stem}_optimal.wav"
    
    try:
        # Convert using ffmpeg with optimal settings for speech analysis
        cmd = [
            'ffmpeg', '-i', str(input_path),
            '-ar', '16000',        # 16kHz sample rate (optimal for Whisper)
            '-ac', '1',            # Mono channel (optimal for speech)
            '-sample_fmt', 's16',  # 16-bit samples
            '-y',                  # Overwrite output file
            str(output_path)
        ]
        
        print(f"Converting {input_path.name} to optimal WAV format...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✅ Conversion successful: {output_path.name}")
            return str(output_path)
        else:
            print(f"❌ Conversion failed: {result.stderr}")
            return str(input_path)
            
    except subprocess.TimeoutExpired:
        print("❌ Conversion timed out")
        return str(input_path)
    except FileNotFoundError:
        print("❌ ffmpeg not found - install ffmpeg for optimal performance")
        return str(input_path)
    except Exception as e:
        print(f"❌ Conversion error: {e}")
        return str(input_path)

def cleanup_converted_file(file_path):
    """Clean up converted file after analysis"""
    try:
        if "_optimal.wav" in file_path and os.path.exists(file_path):
            os.remove(file_path)
            print(f"🧹 Cleaned up: {Path(file_path).name}")
    except Exception as e:
        print(f"⚠️ Cleanup warning: {e}")

if __name__ == "__main__":
    # Test conversion
    test_file = "test.wav"  # Replace with actual test file
    if os.path.exists(test_file):
        converted = convert_to_optimal_wav(test_file)
        print(f"Original: {test_file}")
        print(f"Converted: {converted}")
    else:
        print("No test file found")
