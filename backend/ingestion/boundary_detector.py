import json
from backend.ingestion.validation import (
    VALID_DECISIONS,
    validate_boundary_coverage,
    validate_llm_decisions,
)
from backend.llm.llm_client import get_groq_client

# keep this aligned with the model configured for your Groq account
MODEL_NAME = "openai/gpt-oss-20b"

# Keep the original constant name so existing imports continue working.
VALID_DECISION = VALID_DECISIONS


def build_prompt(video_title, window):
    """
    Prepare the prompt containg all blocks and boundaires
    belonging to one context window
    """
    
    # Include only the information the llm needs
    blocks_data=[
         {
            "block_id": block["block_id"],
            "start_time": block["start_time"],
            "end_time": block["end_time"],
            "text": block["text"]
        }
         
         for block in window["blocks"]
    ]
    
    
    boundaries_data = window["boundaries"]
    
    # JSON serialization preserves the structire of our data
    return f"""
You are an expert DSA transcript semantic boundary detector.

VIDEO TITLE:
{video_title}

CANDIDATE BLOCKS:
{json.dumps(blocks_data, ensure_ascii=False, indent=2)}

BOUNDARIES TO EVALUATE:
{json.dumps(boundaries_data, indent=2)}

YOUR TASK:

Evaluate every supplied boundary using the surrounding blocks.

Choose exactly one decision for each boundary:

1. CONTINUE:
   Both blocks belong to the same teaching unit.
   Examples, explanations, code walkthroughs and analogies
   usually continue the same unit.

2. SPLIT_BEFORE:
   The current block begins a genuinely new,
   sufficiently distinct teaching unit or concept.

3. UNCERTAIN:
   There is insufficient context to make a reliable decision.

IMPORTANT RULES:

- Evaluate every supplied boundary exactly once.
- Do not invent boundary IDs.
- Do not omit boundary IDs.
- Do not modify block text.
- A change of sentence or example does not automatically
  mean a new semantic chunk.
- A mention of another DSA topic does not automatically
  mean a new teaching unit.
- Use the actual teaching context to decide.
- When evidence is insufficient, choose UNCERTAIN.
- DO NOT ADD DATA ON YOUR OWN 
-DO NOT HALLICINATE AT ALL COSTS.

RETURN ONLY VALID JSON in this exact structure:

{{
    "decisions": [
        {{
            "boundary_id": "B1_B2",
            "decision": "CONTINUE",
            "reason": "Short explanation of the decision."
        }}
    ]
}}
"""


def validate_decisions(response_data, window):
    """
    Verify that the LLM returned valid decisions for one context window.

    Delegates to the shared validator in backend.ingestion.validation so
    validation rules live in a single place.

    Args:
        response_data: Parsed JSON dict returned by the LLM.
        window: Context window dict containing expected boundaries.

    Returns:
        List of validated decision dictionaries.

    Raises:
        ValueError: If response format, labels, reasons, or coverage fail.
    """
    return validate_llm_decisions(response_data, window)
    
    
    
    
def detect_window_boundaries(video_title , window):
    """
    Send one context window to Groq and validate its decisions.
    """
    
    # A window with no boundaries needs no API request 
    if not window["boundaries"]:
        return []
            
    
    client = get_groq_client()
    prompt = build_prompt(video_title , window)
    
    response = client.chat.completions.create(
        model = MODEL_NAME,
        messages=[
            {
                 "role": "system",
                "content": (
                    "You classify semantic boundaries in DSA "
                    "teaching transcripts. Return valid JSON only."
                )
            },
            {
                "role":"user",
                "content":prompt
            }
        ],
        response_format={"type": "json_object"},
        temperature =0
    )
    
    # extract the actual response text
    content = response.choices[0].message.content
    
    if not content:
        raise ValueError(
            f"Empty LLM response for window {window['window_id']}"
        ) 
        
        
    # Convert JSON text into a Python dictionary.
    try:
        response_data = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON returned for window {window['window_id']}: {error}"
        ) from error

    # Never accept unvalidated LLM decisions.
    return validate_decisions(response_data, window)


def detect_all_windows(video_title, windows):
    """
    Process context windows sequentially and verify full boundary coverage.

    If one window fails, stop and report which window failed. After all
    windows complete, verify that every expected boundary was evaluated
    exactly once with no missing, duplicate, or unexpected IDs.

    Args:
        video_title: Title of the video being processed.
        windows: List of context window dicts to evaluate.

    Returns:
        Combined list of validated boundary decision dicts.

    Raises:
        RuntimeError: If boundary detection fails for any window.
        ValueError: If input windows duplicate boundary IDs or merged
            decisions do not match the expected boundary set.
    """
    # Collect expected IDs before making any API calls so duplicate window
    # boundaries fail fast instead of wasting LLM requests.
    expected_ids = [
        boundary["boundary_id"]
        for window in windows
        for boundary in window["boundaries"]
    ]
    validate_boundary_coverage(expected_ids, expected_ids)

    all_decisions = []

    for window in windows:

        window_id = window["window_id"]

        print(f"\nProcessing window {window_id}...")

        try:
            decisions = detect_window_boundaries(
                video_title,
                window
            )

        except Exception as error:
            raise RuntimeError(
                f"Boundary detection failed at window {window_id}: "
                f"{error}"
            ) from error

        all_decisions.extend(decisions)

        print(
            f"Window {window_id} completed: "
            f"{len(decisions)} boundaries evaluated."
        )

    # Confirm the merged decision set matches every expected boundary
    # exactly once (catches duplicates, missing IDs, and unexpected IDs).
    all_ids = [
        item["boundary_id"]
        for item in all_decisions
    ]
    validate_boundary_coverage(expected_ids, all_ids)

    print("\nAll windows processed successfully.")

    return all_decisions
     
    
        
        
        
        
          
    