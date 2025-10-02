#!/usr/bin/env python3
"""
VoxVeratus v2 Enhanced Test Script
Tests the enhanced open-source tech stack with analytics
Target: 30-60s for 167s audio with word count, contribution %, sentiment
"""

import asyncio
import logging
import time
from pathlib import Path
from voxveratus_engine_v2_enhanced import VoxVeratusEngineV2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

async def test_voxveratus_v2_enhanced():
    """Test VoxVeratus v2 Enhanced performance and functionality"""
    
    # Test audio file
    test_audio = Path("../voxveratus/output/test.wav")
    if not test_audio.exists():
        test_audio = Path("test.wav")
    
    if not test_audio.exists():
        logger.error("❌ Test audio file not found. Please provide test.wav")
        return
    
    logger.info("🚀 VoxVeratus v2 Enhanced Performance Test")
    logger.info("=" * 60)
    
    try:
        # Initialize enhanced engine
        logger.info("1. Initializing VoxVeratus v2 Enhanced engine...")
        engine = VoxVeratusEngineV2()
        
        logger.info("2. System Information:")
        logger.info(f"   🖥️  Device: {engine.device}")
        logger.info(f"   🎯 Faster-Whisper: {'✅ Loaded' if engine.asr_model else '❌ Failed'}")
        logger.info(f"   🎯 SpeechBrain: {'✅ Loaded' if engine.diar_model else '❌ Failed'}")
        logger.info(f"   🎯 T5-small: {'✅ Loaded' if engine.summarizer else '❌ Failed'}")
        logger.info(f"   🎯 Sentiment Analyzer: {'✅ Loaded' if engine.sentiment_analyzer else '❌ Failed'}")
        
        logger.info(f"3. Testing enhanced audio analysis with: {test_audio}")
        
        # Run enhanced analysis
        start_time = time.time()
        result = await engine.analyze(str(test_audio))
        total_time = time.time() - start_time
        
        # Display enhanced results
        logger.info("=" * 60)
        logger.info("🎉 VoxVeratus v2 Enhanced Test Results")
        logger.info("=" * 60)
        
        if result["status"] == "success":
            logger.info(f"   ✅ Enhanced analysis completed in {result['processing_time']:.2f}s")
            logger.info(f"   📝 Transcript length: {len(result['results']['transcript'])} chars")
            
            # Enhanced analytics
            analytics = result["analytics"]
            logger.info(f"   📊 Total words: {analytics['total_words']}")
            logger.info(f"   👥 Unique speakers: {analytics['unique_speakers']}")
            logger.info(f"   😊 Average sentiment: {analytics['average_sentiment']:.3f}")
            logger.info(f"   📈 Segments created: {len(result['results']['diarized_segments'])}")
            logger.info(f"   🎯 Key points: {len(result['results']['key_points'])} chars")
            logger.info(f"   ✅ Action items: {len(result['results']['action_items'])} items")
            
            logger.info("")
            logger.info("   Enhanced Tech Stack Used:")
            for component, model in result['metadata']['models'].items():
                logger.info(f"   - {component.title()}: {model}")
            
            logger.info("")
            logger.info("   Performance Breakdown:")
            for stage, timing in result['metadata']['performance_breakdown'].items():
                logger.info(f"   - {stage.replace('_', ' ').title()}: {timing}")
            
            # Speaker analytics
            logger.info("")
            logger.info("   Speaker Analytics:")
            for i, seg in enumerate(result['results']['diarized_segments'][:3], 1):
                logger.info(f"   {i}. {seg['speaker']}: {seg['word_count']} words ({seg['contribution_percent']:.1f}%) - {seg['sentiment']['label']} ({seg['sentiment']['score']:.3f})")
            
            # Performance assessment
            target_time = 120  # CPU target: 60-120s
            if result['processing_time'] <= target_time:
                logger.info(f"   🚀 ENHANCED PERFORMANCE TARGET MET! ({result['processing_time']:.2f}s ≤ {target_time}s)")
            else:
                logger.info(f"   ⚠️  Above enhanced target ({result['processing_time']:.2f}s > {target_time}s)")
            
            # Show sample results
            if result['results']['action_items']:
                logger.info("")
                logger.info("   Sample Action Items:")
                for i, item in enumerate(result['results']['action_items'][:2], 1):
                    logger.info(f"   {i}. {item.get('owner', 'Unknown')}: {item.get('action', 'No action')}")
            
        else:
            logger.error("❌ Enhanced analysis failed")
            
    except Exception as e:
        logger.error(f"❌ Enhanced test failed: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("")
    logger.info("✅ VoxVeratus v2 Enhanced test completed!")

if __name__ == "__main__":
    asyncio.run(test_voxveratus_v2_enhanced())
