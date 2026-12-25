
def build_candidate_blocks(segments, max_chars=500, max_gap=10):
    """
    Groups fragmented transcript segments into candidate text blocks.

    Each block preserves original segment IDs and timestamps.
    These are candidate blocks, NOT final semantic chunks.
    """

    blocks = []
    current_segments = []
    current_segment_ids = []
    current_text = ""
    start_time = None
    previous_time = None

    def save_block():
        """Save the current candidate block with source references."""
        blocks.append({
            "block_id": len(blocks) + 1,
            "start_time": start_time,
            "end_time": previous_time,
            "segment_ids": current_segment_ids.copy(),
            "text": current_text.strip()
        })

    for segment_id, segment in enumerate(segments):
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
            save_block()

            current_segments = []
            current_segment_ids = []
            current_text = ""
            start_time = None

        if not current_segments:
            start_time = timestamp

        current_segments.append(segment)
        current_segment_ids.append(segment_id)
        current_text += " " + text
        previous_time = timestamp

    # Save the final block.
    if current_segments:
        save_block()

    return blocks

