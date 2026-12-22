from youtube_transcript_api import YouTubeTranscriptApi
from backend.ingestion.playlist_extractor import extract_playlist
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
    


# def extract_all_transcripts(playlist)    
def extract_all_transcript(videos , transcript_list):
    size = len(videos)
    if transcript_list is None:
        transcript_list = []
    load =0
    
    for video in videos:
        id = video["video_id"]
        if id is not None:
            
            print(f" - {load-1} /{size}")
            transcript = extract_transcript(id)
            transcript_list.append(transcript)
    print("transcript_list size :" ,len(transcript_list))
    return transcript_list            