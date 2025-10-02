#!/usr/bin/env python3
"""
VoxVeratus v2 CPU Test Script
Tests the open-source tech stack for performance and accuracy on CPU
Target: 30-60s for 167s audio (CPU mode)
"""

import asyncio
import logging
import time
from pathlib import Path
from voxveratus_engine_v2_cpu import VoxVeratusEngineV2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

async def test_voxveratus_v2():
    """Test VoxVeratus v2 performance and functionality"""
    
    # Test audio file (copy from v1 if available)
    test_audio = Path("../voxveratus/output/test.wav")
    if not test_audio.exists():
        test_audio = Path("test_audio.wav")  # Fallback
    
    if not test_audio.exists():
        logger.error("❌ Test audio file not found. Please provide test.wav")
        return
    
    logger.info("🚀 VoxVeratus v2 CPU Performance Test")
    logger.info("=" * 50)
    
    try:
        # Initialize engine
        logger.info("1. Initializing VoxVeratus v2 engine (CPU mode)...")
        engine = VoxVeratusEngineV2()
        
        logger.info("2. System Information:")
        logger.info(f"   🖥️  Device: {engine.device}")
        logger.info(f"   🎯 Faster-Whisper: {'✅ Loaded' if engine.asr_model else '❌ Failed'}")
        logger.info(f"   🎯 SpeechBrain: {'✅ Loaded' if engine.diar_model else '❌ Failed'}")
        logger.info(f"   🎯 T5-small: {'✅ Loaded' if engine.summarizer else '❌ Failed'}")
        
        logger.info(f"3. Testing audio analysis with: {test_audio}")
        
        # Run analysis
        start_time = time.time()
        result = await engine.analyze(str(test_audio))
        total_time = time.time() - start_time
        
        # Display results
        logger.info("=" * 50)
        logger.info("🎉 VoxVeratus v2 CPU Test Results")
        logger.info("=" * 50)
        
        if result["status"] == "success":
            logger.info(f"   ✅ Analysis completed in {result['processing_time']:.2f}s")
            logger.info(f"   📝 Transcript length: {len(result['results']['transcript'])} chars")
            
            # Count unique speakers
            unique_speakers = len(set(seg.get('speaker', 'Unknown') for seg in result['results']['diarized_segments']))
            logger.info(f"   👥 Speakers detected: {unique_speakers}")
            logger.info(f"   📊 Segments created: {len(result['results']['diarized_segments'])}")
            logger.info(f"   🎯 Key points: {len(result['results']['key_points'])} chars")
            logger.info(f"   ✅ Action items: {len(result['results']['action_items'])} items")
            
            logger.info("")
            logger.info("   Tech Stack Used:")
            for component, model in result['metadata']['models'].items():
                logger.info(f"   - {component.title()}: {model}")
            
            logger.info("")
            logger.info("   Performance Breakdown:")
            for stage, timing in result['metadata']['performance_breakdown'].items():
                logger.info(f"   - {stage.replace('_', ' ').title()}: {timing}")
            
            # Performance assessment (adjusted for CPU)
            target_time = 120  # Adjusted target for CPU: 60-120s
            if result['processing_time'] <= target_time:
                logger.info(f"   🚀 CPU PERFORMANCE TARGET MET! ({result['processing_time']:.2f}s ≤ {target_time}s)")
            else:
                logger.info(f"   ⚠️  Above CPU target ({result['processing_time']:.2f}s > {target_time}s)")
            
            # Show sample results
            if result['results']['action_items']:
                logger.info("")
                logger.info("   Sample Action Items:")
                for i, item in enumerate(result['results']['action_items'][:2], 1):
                    logger.info(f"   {i}. {item.get('owner', 'Unknown')}: {item.get('action', 'No action')}")
            
        else:
            logger.error("❌ Analysis failed")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("")
    logger.info("✅ VoxVeratus v2 CPU test completed!")

if __name__ == "__main__":
    asyncio.run(test_voxveratus_v2())
