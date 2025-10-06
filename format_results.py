"""
VoxVeratus v2 - Executive Summary Formatter
Clean presentation of analysis results for production deployment
"""

def format_executive_summary(result):
    """Format analysis results into clean executive summary"""
    
    if result["status"] != "success":
        return f"ANALYSIS FAILED: {result.get('message', 'Unknown error')}"
    
    # Extract data
    analytics = result["analytics"]
    segments = result["results"]["diarized_segments"]
    action_items = result["results"]["action_items"]
    key_points = result["results"]["key_points"]
    
    # Calculate duration from segments
    duration_seconds = max(seg["end"] for seg in segments) if segments else 0
    duration_mins = int(duration_seconds // 60)
    duration_secs = int(duration_seconds % 60)
    
    # Format summary
    summary = f"""
MEETING ANALYSIS REPORT
Duration: {duration_mins}:{duration_secs:02d} | Processed in: {result['processing_time']:.0f}s | Speakers: {analytics['unique_speakers']}

KEY INSIGHTS:
• {analytics['total_words']} total words spoken
• {analytics['sentiment_distribution']['positive']} positive, {analytics['sentiment_distribution']['negative']} negative sentiment segments
• Average sentiment: {analytics['average_sentiment']:.3f} ({get_sentiment_label(analytics['average_sentiment'])})

SUMMARY:
{key_points}

ACTION ITEMS:"""
    
    # Add action items
    if action_items:
        for i, item in enumerate(action_items, 1):
            owner = item.get('owner', 'Unknown')
            action = item.get('action', 'No action specified')
            summary += f"\n{i}. {owner}: {action}"
    else:
        summary += "\nNo action items identified"
    
    return summary

def get_sentiment_label(score):
    """Convert sentiment score to readable label"""
    if score >= 0.8:
        return "highly positive"
    elif score >= 0.6:
        return "positive"
    elif score >= 0.4:
        return "neutral"
    elif score >= 0.2:
        return "negative"
    else:
        return "highly negative"

def save_summary_to_file(result, filename="meeting_summary.txt"):
    """Save executive summary to text file"""
    summary = format_executive_summary(result)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(summary)
    return filename

if __name__ == "__main__":
    # Test with sample data
    sample_result = {
        "status": "success",
        "processing_time": 88.21,
        "results": {
            "key_points": "Discussion about testing transcription program and converting audio to MP3 format for delivery to Mark.",
            "action_items": [
                {"owner": "You", "action": "Test out transcribe program"},
                {"owner": "You", "action": "Turn transcript into MP3"},
                {"owner": "You", "action": "Deliver MP3 to Mark"}
            ],
            "diarized_segments": [{"end": 167.8}]
        },
        "analytics": {
            "total_words": 384,
            "unique_speakers": 2,
            "average_sentiment": 0.992,
            "sentiment_distribution": {"positive": 15, "negative": 10}
        }
    }
    
    print(format_executive_summary(sample_result))
