    async def extract_key_points(self, transcript: str) -> str:
        """Optimized summarization with T5-small"""
        if len(transcript.split()) < 10:
            return "No summary: transcript too short"
        
        # Aggressive truncation for T5-small (max 400 tokens to stay under 512 limit)
        words = transcript.split()
        if len(words) > 400:
            transcript = ' '.join(words[:400])
            logger.info("Truncated transcript to 400 tokens for T5 compatibility")
        
        word_count = len(transcript.split())
        max_length = min(150, max(30, word_count // 3))  # Reduced lengths
        min_length = min(15, max_length // 3)
        
        logger.info(f"Optimized summarizing {word_count} words...")
        start_time = time.time()
        
        result = self.summarizer(
            transcript,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True  # Force truncation
        )
        
        summary_time = time.time() - start_time
        logger.info(f"✅ Optimized summarization complete in {summary_time:.2f}s")
        return result[0]["summary_text"]
