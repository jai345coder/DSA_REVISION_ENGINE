import tiktoken

# Approximate tokenizer for the GPT_OSS frendly
ENCODING = tiktoken.get_encoding("o200k_base")

def count_tokens(text):
    #Estimate the number of token in a text
    return len(ENCODING.encode(text))




def build_context_windows(blocks, max_tokens=550):
    """
    Groups sequential candidate blocks into context windows.

    Each window overlaps the previous window by one block.
    Every adjacent boundary should be evaluated exactly once.
    """

    windows = []
    token_counts = [
        count_tokens(block["text"])
        for block in blocks
    ]

    start = 0
    total_blocks = len(blocks)

    while start < total_blocks:

        window_blocks = []
        total_tokens = 0

        # 'end' points to the next block we haven't added.
        end = start

        while end < total_blocks:

            block_tokens = token_counts[end]

            # Stop if adding this block exceeds the limit.
            if window_blocks and total_tokens + block_tokens > max_tokens:

                # If only one block fits, include the next block too.
                # We need at least two blocks to judge a boundary.
                if len(window_blocks) == 1:
                    window_blocks.append(blocks[end])
                    total_tokens += block_tokens
                    end += 1

                break

            # Add the current block to this window.
            window_blocks.append(blocks[end])
            total_tokens += block_tokens
            end += 1

        # Create adjacent boundary records.
        boundaries = []

        for i in range(1, len(window_blocks)):

            previous_block = window_blocks[i - 1]
            current_block = window_blocks[i]

            boundaries.append({
                "boundary_id": (
                    f"B{previous_block['block_id']}"
                    f"_B{current_block['block_id']}"
                ),
                "previous_block_id": previous_block["block_id"],
                "current_block_id": current_block["block_id"]
            })

        # Save the completed window.
        windows.append({
            "window_id": len(windows) + 1,
            "block_ids": [
                block["block_id"] for block in window_blocks
            ],
            "token_count": total_tokens,
            "blocks": window_blocks,
            "boundaries": boundaries
        })

        # All blocks have been processed.
        if end >= total_blocks:
            break

        # Start the next window with the previous window's last block.
        # This creates exactly one block of overlap.
        if len(window_blocks) > 1:
            start = end - 1
        else:
            start = end

    return windows
