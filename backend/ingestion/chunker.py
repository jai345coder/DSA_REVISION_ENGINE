
def build_candidate_blocks(segments, max_chars=500, max_gap=10):
    """
    Groups fragmented transcript segments into candidate text blocks.

    These are NOT final semantic chunks.
    They will be used for embedding-based boundary detection.
    """

    blocks = []
    current_segments = []
    current_text = ""
    start_time = None
    previous_time = None

    for segment in segments:
        timestamp = segment["start"]
        text = segment["text"].strip()

        if not text:
            continue

        time_gap = (
            timestamp - previous_time
            if previous_time is not None
            else 0
        )

        should_split = (
            current_segments
            and (
                len(current_text) + len(text) > max_chars
                or time_gap > max_gap
            )
        )

        if should_split:
            blocks.append({
                "start_time": start_time,
                "end_time": previous_time,
                "text": current_text.strip()
            })

            current_segments = []
            current_text = ""
            start_time = None

        if not current_segments:
            start_time = timestamp

        current_segments.append(segment)
        current_text += " " + text
        previous_time = timestamp

    # Save the final block
    if current_segments:
        blocks.append({
            "start_time": start_time,
            "end_time": previous_time,
            "text": current_text.strip()
        })

    return blocks
