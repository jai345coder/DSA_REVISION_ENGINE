
from backend.ingestion.transcipt_extractor import( extract_transcript , extract_all_transcript)
from backend.ingestion.playlist_extractor import extract_playlist
# Replace with the first video ID from your playlist output
video_id = "Yp1G_KY7-wY"
# used for extracting a sing video transcript from its single id 
# transcript = extract_transcript(video_id)
PLAYLIST_URL = "https://youtube.com/playlist?list=PLbJhGqY-mq47k_WLUtzVjmarUm1EuXPj2"

# extract a list of videos in a list 
videos = extract_playlist(PLAYLIST_URL)

Transcript = []
# extract all trannscript 
# extract_all_transcript(videos , Transcript)
# print("Video ID:", transcript["video_id"])
# print("Language:", transcript["language"])
# print("Generated:", transcript["is_generated"])
# print("Total segments:", len(transcript["segments"]))

print("\nFirst 3 transcript segments:")

print(Transcript)
