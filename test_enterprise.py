#!/usr/bin/env python3
"""
VoxVeratus v2 Enterprise Test Script
Tests the enterprise-grade portable audio analysis system
"""

import asyncio
import logging
import time
from pathlib import Path
from voxveratus_engine_v2_enterprise import VoxVeratusEngineV2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

async def test_voxveratus_v2_enterprise():
    """Test VoxVeratus v2 Enterprise performance and functionality"""
    
    # Test audio file
    test_audio = Path("../voxveratus/output/test.wav")
    if not test_audio.exists():
        test_audio = Path("test.wav")
    
    if not test_audio.exists():
        logger.error("❌ Test audio file not found. Please provide test.wav")
        return
    
    logger.info("🚀 VoxVeratus v2 Enterprise Performance Test")
    logger.info("=" * 80)
    
    try:
        # Initialize enterprise engine
        logger.info("1. Initializing VoxVeratus v2 Enterprise engine...")
        engine = VoxVeratusEngineV2()
        
        logger.info("2. Enterprise System Information:")
        logger.info(f"   🖥️  Device: {engine.device}")
        logger.info(f"   📁 Cache Directory: {engine.cache_dir}")
        logger.info(f"   🎯 Faster-Whisper: {'✅ Loaded' if engine.asr_model else '❌ Failed'}")
        logger.info(f"   🎯 SpeechBrain: {'✅ Loaded' if engine.diar_model else '❌ Failed'}")
        logger.info(f"   🎯 Summarizer: {'✅ Loaded' if engine.summarizer else '❌ Failed'}")
        logger.info(f"   🎯 Sentiment Analyzer: {'✅ Loaded' if engine.sentiment_analyzer else '❌ Failed'}")
        
        logger.info(f"3. Testing enterprise audio analysis with: {test_audio}")
        
        # Run enterprise analysis
        start_time = time.time()
        result = await engine.analyze(str(test_audio))
        total_time = time.time() - start_time
        
        # Display enterprise results
        logger.info("=" * 80)
        logger.info("🎉 VoxVeratus v2 Enterprise Test Results")
        logger.info("=" * 80)
        
        if result["status"] == "success":
            logger.info(f"   ✅ Enterprise analysis completed in {result['processing_time']:.2f}s")
            logger.info(f"   📝 Transcript length: {len(result['results']['transcript'])} chars")
            
            # Enterprise analytics
            analytics = result["analytics"]
            logger.info(f"   📊 Total words: {analytics['total_words']}")
            logger.info(f"   👥 Unique speakers: {analytics['unique_speakers']}")
            logger.info(f"   😊 Average sentiment: {analytics['average_sentiment']:.3f}")
            logger.info(f"   📈 Segments created: {len(result['results']['diarized_segments'])}")
            logger.info(f"   🎯 Key points: {len(result['results']['key_points'])} chars")
            logger.info(f"   ✅ Action items: {len(result['results']['action_items'])} items")
            
            # Sentiment distribution
            sentiment_dist = analytics['sentiment_distribution']
            logger.info(f"   😊 Positive segments: {sentiment_dist['positive']}")
            logger.info(f"   😞 Negative segments: {sentiment_dist['negative']}")
            
            logger.info("")
            logger.info("   Enterprise Tech Stack Used:")
            for component, model in result['metadata']['models'].items():
                logger.info(f"   - {component.title()}: {model}")
            
            logger.info("")
            logger.info("   Performance Breakdown:")
            for stage, timing in result['metadata']['performance_breakdown'].items():
                logger.info(f"   - {stage.replace('_', ' ').title()}: {timing}")
            
            logger.info("")
            logger.info("   Enterprise Enhancements Applied:")
            for enhancement in result['metadata']['enhancements']:
                logger.info(f"   ✅ {enhancement}")
            
            # Performance assessment
            target_time = 50  # Enterprise target: 40-50s
            if result['processing_time'] <= target_time:
                logger.info(f"   🚀 ENTERPRISE PERFORMANCE TARGET MET! ({result['processing_time']:.2f}s ≤ {target_time}s)")
            else:
                logger.info(f"   ⚠️  Above enterprise target ({result['processing_time']:.2f}s > {target_time}s)")
            
            # Show sample results
            if result['results']['action_items']:
                logger.info("")
                logger.info("   Enterprise Action Items:")
                for i, item in enumerate(result['results']['action_items'][:3], 1):
                    logger.info(f"   {i}. {item.get('owner', 'Unknown')}: {item.get('action', 'No action')}")
            
        else:
            logger.error("❌ Enterprise analysis failed")
            logger.error(f"Error: {result.get('message', 'Unknown error')}")
            
    except Exception as e:
        logger.error(f"❌ Enterprise test failed: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("")
    logger.info("✅ VoxVeratus v2 Enterprise test completed!")

if __name__ == "__main__":
    asyncio.run(test_voxveratus_v2_enterprise())
