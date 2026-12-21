
from backend.ingestion.transcipt_extractor import extract_transcript

# Replace with the first video ID from your playlist output
video_id = "Yp1G_KY7-wY"

transcript = extract_transcript(video_id)

print("Video ID:", transcript["video_id"])
print("Language:", transcript["language"])
print("Generated:", transcript["is_generated"])
print("Total segments:", len(transcript["segments"]))

print("\nFirst 3 transcript segments:")

for segment in transcript["segments"][:3]:
    print(segment)
