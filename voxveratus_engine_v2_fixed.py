        # Transcription with compatible VAD parameters
        logger.info("Starting enhanced transcription...")
        try:
            # Try with enhanced VAD parameters first
            segments, info = self.asr_model.transcribe(
                temp_audio,
                vad_filter=True,
                vad_parameters={"threshold": 0.6, "min_speech_duration": 0.3},
                beam_size=5,
                language="en"
            )
        except TypeError:
            # Fallback to basic VAD parameters for older versions
            logger.info("Using fallback VAD parameters for compatibility")
            segments, info = self.asr_model.transcribe(
                temp_audio,
                vad_filter=True,
                vad_parameters={"threshold": 0.6},
                beam_size=5,
                language="en"
            )
