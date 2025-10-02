#!/usr/bin/env python3
"""
VoxVeratus v2 Final Enhanced Test Script
Tests the comprehensive enhanced open-source tech stack
Target: 30-40s for 167s audio with all optimizations
"""

import asyncio
import logging
import time
from pathlib import Path
from voxveratus_engine_v2_final import VoxVeratusEngineV2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

async def test_voxveratus_v2_final():
    """Test VoxVeratus v2 Final Enhanced performance and functionality"""
    
    # Test audio file
    test_audio = Path("../voxveratus/output/test.wav")
    if not test_audio.exists():
        test_audio = Path("test.wav")
    
    if not test_audio.exists():
        logger.error("❌ Test audio file not found. Please provide test.wav")
        return
    
    logger.info("🚀 VoxVeratus v2 Final Enhanced Performance Test")
    logger.info("=" * 70)
    
    try:
        # Initialize final enhanced engine
        logger.info("1. Initializing VoxVeratus v2 Final Enhanced engine...")
        engine = VoxVeratusEngineV2()
        
        logger.info("2. System Information:")
        logger.info(f"   🖥️  Device: {engine.device}")
        logger.info(f"   🎯 Faster-Whisper: {'✅ Loaded' if engine.asr_model else '❌ Failed'}")
        logger.info(f"   🎯 SpeechBrain: {'✅ Loaded' if engine.diar_model else '❌ Failed'}")
        logger.info(f"   🎯 T5-small + Tokenizer: {'✅ Loaded' if engine.summarizer else '❌ Failed'}")
        logger.info(f"   🎯 Sentiment Analyzer: {'✅ Loaded' if engine.sentiment_analyzer else '❌ Failed'}")
        
        logger.info(f"3. Testing final enhanced audio analysis with: {test_audio}")
        
        # Run final enhanced analysis
        start_time = time.time()
        result = await engine.analyze(str(test_audio))
        total_time = time.time() - start_time
        
        # Display enhanced results
        logger.info("=" * 70)
        logger.info("🎉 VoxVeratus v2 Final Enhanced Test Results")
        logger.info("=" * 70)
        
        if result["status"] == "success":
            logger.info(f"   ✅ Final enhanced analysis completed in {result['processing_time']:.2f}s")
            logger.info(f"   📝 Transcript length: {len(result['results']['transcript'])} chars")
            
            # Enhanced analytics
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
            logger.info("   Final Enhanced Tech Stack Used:")
            for component, model in result['metadata']['models'].items():
                logger.info(f"   - {component.title()}: {model}")
            
            logger.info("")
            logger.info("   Performance Breakdown:")
            for stage, timing in result['metadata']['performance_breakdown'].items():
                logger.info(f"   - {stage.replace('_', ' ').title()}: {timing}")
            
            logger.info("")
            logger.info("   Enhancements Applied:")
            for enhancement in result['metadata']['enhancements']:
                logger.info(f"   ✅ {enhancement}")
            
            # Speaker analytics with enhanced details
            logger.info("")
            logger.info("   Enhanced Speaker Analytics:")
            speaker_stats = {}
            for seg in result['results']['diarized_segments'][:5]:  # Show first 5
                speaker = seg['speaker']
                if speaker not in speaker_stats:
                    speaker_stats[speaker] = {'words': 0, 'segments': 0, 'positive': 0, 'negative': 0}
                speaker_stats[speaker]['words'] += seg['word_count']
                speaker_stats[speaker]['segments'] += 1
                if seg['sentiment']['label'] == 'POSITIVE':
                    speaker_stats[speaker]['positive'] += 1
                else:
                    speaker_stats[speaker]['negative'] += 1
            
            for i, (speaker, stats) in enumerate(speaker_stats.items(), 1):
                total_segs = stats['segments']
                pos_pct = (stats['positive'] / total_segs * 100) if total_segs > 0 else 0
                logger.info(f"   {i}. {speaker}: {stats['words']} words, {stats['segments']} segments, {pos_pct:.1f}% positive")
            
            # Performance assessment
            target_time = 45  # Enhanced target: 30-45s
            if result['processing_time'] <= target_time:
                logger.info(f"   🚀 FINAL ENHANCED PERFORMANCE TARGET MET! ({result['processing_time']:.2f}s ≤ {target_time}s)")
            else:
                logger.info(f"   ⚠️  Above enhanced target ({result['processing_time']:.2f}s > {target_time}s)")
            
            # Show sample results
            if result['results']['action_items']:
                logger.info("")
                logger.info("   Enhanced Action Items:")
                for i, item in enumerate(result['results']['action_items'][:3], 1):
                    logger.info(f"   {i}. {item.get('owner', 'Unknown')}: {item.get('action', 'No action')}")
            
        else:
            logger.error("❌ Final enhanced analysis failed")
            
    except Exception as e:
        logger.error(f"❌ Final enhanced test failed: {e}")
        import traceback
        traceback.print_exc()
    
    logger.info("")
    logger.info("✅ VoxVeratus v2 Final Enhanced test completed!")

if __name__ == "__main__":
    asyncio.run(test_voxveratus_v2_final())
