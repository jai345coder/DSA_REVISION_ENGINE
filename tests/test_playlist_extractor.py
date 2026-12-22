from backend.ingestion.playlist_extractor import extract_playlist


PLAYLIST_URL = "https://youtube.com/playlist?list=PLbJhGqY-mq47k_WLUtzVjmarUm1EuXPj2"


videos = extract_playlist(PLAYLIST_URL)

print(f"\nTotal videos extracted: {len(videos)}")

for video in videos:
    
    print(video["title"])
