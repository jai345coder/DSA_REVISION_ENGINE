
import yt_dlp
# Given a YouTube playlist URL, extract the metadata of every video in that playlist.
# using yt-dlp
# yt-dlp provides a Python class called YoutubeDL.

# We can use it to: @extract_info()
# - Read a playlist URL.
# - Extract playlist information.
# - Return video metadata as a Python dictionary.
# - Skip downloading the actual videos.

def extract_playlist(playlist_url):
  ydl_options = {
       "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True
  }
  
#   create YoutubeDL instance
  with yt_dlp.YoutubeDL(ydl_options) as ydl:
    # extract playlist info
    playlist_data = ydl.extract_info(
        playlist_url,
        download=False
    )
    
    # if no playlist found
    if not playlist_url :
        raise ValueError("⚠️ Unable to extract playlist info")
    
    
    videos = []
    
    # iterate through playList entries
    for entry in playlist_data.get("entries", []):
        
        
        if not entry:
            continue
        
        video_id = entry.get("id")
        
        if not video_id:
           continue
       
       
        video = {
           "video_id": video_id,
           "title":entry.get("title"),
           "url" : f"https://www.youtube.com/watch?v={video_id}"
       }
        
        videos.append(video)
        
    
    return videos        
        
            
        