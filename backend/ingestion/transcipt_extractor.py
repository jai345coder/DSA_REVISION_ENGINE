from youtube_transcript_api import YouTubeTranscriptApi

def extract_transcript(video_id):
    # create API client
    ytt_api = YouTubeTranscriptApi();
    
    # now we will fetch transcript (english)
    fetched_transcript = ytt_api.fetch(
        video_id,
        languages=["en", 'hi']
    )
    
    # convert the trancspt into dictoinaries
    transcript_data = fetched_transcript.to_raw_data()
    
    return {
        "video_id": video_id,
        "language": fetched_transcript.language,
        "language_code": fetched_transcript.language_code,
        "is_generated": fetched_transcript.is_generated,
        "segments": transcript_data
    }