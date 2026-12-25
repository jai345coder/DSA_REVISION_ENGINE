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

    """Group sequencial candidates blocks into context window
    one block overlaps between concutive windows ,Each boundary is assigend to exact one window"""
    
    windows = []
    
    # caculate the token count instead of repeatedly.
    token_counts = [
        count_tokens(block["text"])
        for block in blocks
    ]
    start =0
    while start < len(blocks):
        
        window_blocks = []
        total_tokens = 0;
        index = start 
        
        
        # build one wiundow without exceeding the token budget
        # except when nessary to preserver a boundary's context
        
        while index < len(blocks):
            block_tokens = token_counts[index]
            
            
            """1. Is the @current window already holding at least one block?
               2. Would adding the next block exceed our token budget?"""
            
            if window_blocks and total_tokens + block_tokens > max_tokens:
                
                 # Always include at least two blocks when possible.
                # This ensures an oversized block doesn't hide
                # the boundary between itself and the next block.
                
                
                # even if a single block + next block exceed the token_limit we still add it 
                # to maintain the context relation between them 
                # Why? We need at least two blocks to judge a boundary between them.
                if len(window_blocks) == 1:
                    window_blocks.append(blocks[index])
                    total_tokens += block_tokens
                    index +=1
                
                
                break  #current window finised !
            
            
            window_blocks.append(blocks[index])
            total_tokens += block_tokens
            index += 1  
            
            
            # Create decisions for adjacent blocks inside the window '
            boundaries = []
            
            for i in range(1 , len(window_blocks)):
                
                # B(i)-B(i-1) context 
                previous_block = window_blocks[i-1] # previos block
                current_block = window_blocks[i] # current block
                
                
                boundaries.append({
                    #ex : judge the transistio between preious and current block 
                    # like a connection pipleine between two nodes
                     "boundary_id": ( 
                         
                    f"B{previous_block['block_id']}"
                    f"_B{current_block['block_id']}"
                ),
                "previous_block_id": previous_block["block_id"],
                "current_block_id": current_block["block_id"]
                })
                
                windows.append({
                      "window_id": len(windows) + 1,
                      "block_ids": [
                 block["block_id"] for block in window_blocks
                         ],
              "token_count": total_tokens,
              "blocks": window_blocks,
                   "boundaries": boundaries
                })
                
                if index >= len(blocks):
                    break
                
                 # Reuse the final block as context in the next window.
        # If only one block was included, advance without overlap.
        start = index - 1 if len(window_blocks) > 1 else index

    return windows