# convert raw timestamped transcript text into structured Python data.
#to identify time stamps
import re 
import json
from pathlib import Path

# @REGEX 
# ###
# - \[ — opening bracket.
# - \d{2}:\d{2} — matches 00:01.
# - (?::\d{2})? — optionally matches another :35.
# - \] — closing bracket.
# - (.*) — captures the remaining transcript text.
# ###

def parse_time_stamped_line(line):
    # match time stamp at the beginnning of the line
    match = re.match(r"\[(\d{2}:\d{2}(?::\d{2})?)\]\s*(.*)", line)
    
    if not match:
        return None
    
    # take the timestamp from txt
    timestamp = match.group(1)
    content = match.group(2)
    
    # convert timestamp into seconds 
    parts = list(map(int , timestamp.split(":")))
    # if MM:SS form
    if len(parts) == 2:
        minutes , seconds = parts
        total_seconds = minutes * 60 + seconds
    else:
        hours , minutes , seconds = parts
        total_seconds = hours * 3600 + minutes * 60 + seconds
    
    
    
    return {
        "start": total_seconds,
        "text": content
    }    
    
    
    
def parse_transcript_file(file_path):
    segments = []
    #open a file and read
    with open (file_path, "r" , encoding="utf-8") as file:
        for line in file:#read one line at a time
            result = parse_time_stamped_line(line.strip())#parse the content
            
            if result is not None:
                segments.append(result)#store if the segment is valid to store
                
                
    return segments


# print(parse_time_stamped_line(
#     "[01:12] Explaining binary search"
# ))


# result = parse_transcript_file(
#     "data/raw_transcripts/transcripts/001 - 2025-10-10 - The Best and Fastest Way To Learn DSA in 2026 _ DSA Patterns by IITian.txt"
# )

# print("Total segments:", len(result))
# print("First 3 segments:", result[:3])




# if __name__ == "__main__":
#     manifest_path = "data/raw_transcripts/manifest.json"
    
#     with open(manifest_path , "r" , encoding="utf-8") as file:
#         manifest = json.load(file)
        
    
    
#     print("Manifest type:", type(manifest))
#     print("Manifest keys:", manifest.keys())

#     print("\nFirst video record:")
#     print(manifest["videos"][0]) 
    
    



def parse_video(video , transcript_root):
    
    # Locate the corrosponding transcript file
    file_path = Path(transcript_root) / video["output_file"]
    
    # Parse transcript segment
    segment = parse_transcript_file(file_path)
    
    # Combine metadata and transcript 
    return{ 
         "video_id": video["video_id"],
        "title": video["title"],
        "url": f"https://www.youtube.com/watch?v={video['video_id']}",
        "language": video["language"],
        "segments": segment
    }
    
    
# first_video = manifest["videos"][0]

# result = parse_video(
#     first_video,
#     "data/raw_transcripts"
# )  


# print("Video:", result["title"])
# print("Video ID:", result["video_id"])
# print("Total segments:", len(result["segments"]))
# print("First segment:", result["segments"][0])  




def parse_all_video():
    # .used for storing the video
    processed_video = []

    manifest_path = "data/raw_transcripts/manifest.json"
    
    # open the file of manifest.json
    with open(manifest_path , "r" , encoding="utf-8") as file:
        manifest = json.load(file)
    
    # process the video ans store it
    for video in manifest["videos"]:
        result = parse_video(video , "data/raw_transcripts")
        processed_video.append(result)
            

    return processed_video





def save_processed_videos(processed_video):
    output_dir = Path("data/processed")
    
    output_dir.mkdir(parents=True , exist_ok=True) 
    output_file = output_dir / "processed_transcripts.json"
    with open(output_file , "w" , encoding="utf-8") as file:
        json.dump(
            processed_video,
            file ,
            indent=2,
            ensure_ascii=False
        )
        
    print("✅ Processed transcripts saved succesfuly")    
    
    
    
    

    
if __name__ == "__main__":

    processed_videos = parse_all_video()

    print("Total videos:", len(processed_videos))

    save_processed_videos(processed_videos)

    # Read back the saved file to verify it can be loaded cleanly.
    with open(
        "data/processed/processed_transcripts.json",
        "r",
        encoding="utf-8",
    ) as file:
        saved_data = json.load(file)

    print("Videos saved:", len(saved_data))
    print("First video:", saved_data[0]["title"])
    print("Last video:", saved_data[-1]["title"])
