#!/usr/bin/env python3
"""
VoxVeratus v2 Production Test
Clean executive summary output for deployment
"""

import asyncio
import logging
from pathlib import Path
from voxveratus_engine_v2_enterprise import VoxVeratusEngineV2
from format_results import format_executive_summary, save_summary_to_file

# Configure clean logging (no Unicode issues)
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

async def test_production():
    """Test VoxVeratus v2 with clean executive summary output"""
    
    # Test audio file
    test_audio = Path("test.wav")
    if not test_audio.exists():
        logger.error("Test audio file not found. Please provide test.wav")
        return
    
    print("VoxVeratus v2 - Production Test")
    print("=" * 50)
    
    try:
        # Initialize engine
        logger.info("Initializing VoxVeratus v2 Enterprise...")
        engine = VoxVeratusEngineV2()
        
        logger.info("System ready. Processing audio...")
        
        # Run analysis
        result = await engine.analyze(str(test_audio))
        
        if result["status"] == "success":
            # Display executive summary
            print("\n" + "=" * 60)
            print("EXECUTIVE SUMMARY")
            print("=" * 60)
            
            summary = format_executive_summary(result)
            print(summary)
            
            # Save to file
            filename = save_summary_to_file(result)
            print(f"\nSummary saved to: {filename}")
            
            # Performance check
            target_time = 90
            if result['processing_time'] <= target_time:
                print(f"\nPERFORMANCE: EXCELLENT ({result['processing_time']:.1f}s)")
            else:
                print(f"\nPERFORMANCE: ACCEPTABLE ({result['processing_time']:.1f}s)")
                
        else:
            logger.error(f"Analysis failed: {result.get('message', 'Unknown error')}")
            
    except Exception as e:
        logger.error(f"Test failed: {e}")
    
    print("\nProduction test completed!")

if __name__ == "__main__":
    asyncio.run(test_production())
