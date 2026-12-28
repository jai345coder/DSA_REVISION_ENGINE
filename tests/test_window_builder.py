
import json
from unittest.mock import patch

from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.window_builder import build_context_windows
from backend.ingestion.boundary_detector import (
    validate_decisions,
    detect_all_windows,
)


# --------------------------------------------------
# LOAD PROCESSED TRANSCRIPT
# --------------------------------------------------

with open(
    "data/processed/processed_transcripts.json",
    "r",
    encoding="utf-8"
) as file:
    videos = json.load(file)

video = videos[0]


# --------------------------------------------------
# STAGE 1: GENERATE CANDIDATE BLOCKS
# --------------------------------------------------

blocks = build_candidate_blocks(video["segments"])


# --------------------------------------------------
# STAGE 2: BUILD CONTEXT WINDOWS
# --------------------------------------------------

windows = build_context_windows(
    blocks,
    max_tokens=550
)

print("Video:", video["title"])
print("Candidate blocks:", len(blocks))
print("Total windows:", len(windows))


# --------------------------------------------------
# TEST 0: VERIFY BOUNDARY COVERAGE
# --------------------------------------------------

expected_ids = {
    f"B{blocks[i - 1]['block_id']}_B{blocks[i]['block_id']}"
    for i in range(1, len(blocks))
}

all_boundary_ids = [
    boundary["boundary_id"]
    for window in windows
    for boundary in window["boundaries"]
]

# No boundary should be assigned more than once.
assert len(all_boundary_ids) == len(set(all_boundary_ids)), (
    "Duplicate boundaries detected!"
)

# Every adjacent block pair must have a boundary.
assert set(all_boundary_ids) == expected_ids, (
    "Missing or unexpected boundaries!"
)

print("\nTEST 0 PASSED: Boundary coverage verified.")
print("Expected boundaries:", len(expected_ids))
print("Assigned boundaries:", len(all_boundary_ids))


# --------------------------------------------------
# SINGLE WINDOW TEST SETUP
# --------------------------------------------------

window = windows[0]

print("\nTesting window:", window["window_id"])
print("Expected boundaries:", len(window["boundaries"]))


# --------------------------------------------------
# TEST 1: VALID RESPONSE ACCEPTANCE
# --------------------------------------------------

fake_response = {
    "decisions": [
        {
            "boundary_id": boundary["boundary_id"],
            "decision": "CONTINUE",
            "reason": "Test decision."
        }
        for boundary in window["boundaries"]
    ]
}

validated = validate_decisions(fake_response, window)

assert len(validated) == len(window["boundaries"]), (
    "Valid response was not accepted correctly!"
)

print("\nTEST 1 PASSED: Valid response accepted.")


# --------------------------------------------------
# TEST 2: DUPLICATE ID REJECTION
# --------------------------------------------------

duplicate_response = {
    "decisions": [
        {
            "boundary_id": window["boundaries"][0]["boundary_id"],
            "decision": "CONTINUE",
            "reason": "Duplicate test."
        },
        {
            "boundary_id": window["boundaries"][0]["boundary_id"],
            "decision": "CONTINUE",
            "reason": "Duplicate test."
        }
    ]
}

try:
    validate_decisions(duplicate_response, window)

except ValueError:
    print("TEST 2 PASSED: Duplicate IDs rejected.")

else:
    raise AssertionError("Duplicate IDs were not detected!")


# --------------------------------------------------
# TEST 3: MISSING ID REJECTION
# --------------------------------------------------

missing_response = {
    "decisions": []
}

try:
    validate_decisions(missing_response, window)

except ValueError:
    print("TEST 3 PASSED: Missing IDs rejected.")

else:
    raise AssertionError("Missing IDs were not detected!")


# --------------------------------------------------
# TEST 4: MOCK-BASED ALL-WINDOW ORCHESTRATION
# --------------------------------------------------

def fake_detect_window_boundaries(video_title, window):
    """
    Simulate boundary detection without calling Groq.

    Return one fake decision for every boundary
    in the supplied window.
    """

    return [
        {
            "boundary_id": boundary["boundary_id"],
            "decision": "CONTINUE",
            "reason": "Fake decision for testing."
        }
        for boundary in window["boundaries"]
    ]


# Replace the real detector temporarily.
with patch(
    "backend.ingestion.boundary_detector.detect_window_boundaries",
    side_effect=fake_detect_window_boundaries
):

    all_decisions = detect_all_windows(
        video["title"],
        windows
    )


# --------------------------------------------------
# VERIFY ORCHESTRATION RESULTS
# --------------------------------------------------

# Check the total number of returned decisions.
assert len(all_decisions) == len(expected_ids), (
    "Incorrect number of decisions returned!"
)

# Extract all returned boundary IDs.
returned_ids = {
    item["boundary_id"]
    for item in all_decisions
}

# Check that no expected boundary is missing.
assert returned_ids == expected_ids, (
    "Missing or unexpected decisions returned!"
)

print("\nTEST 4 PASSED: All windows processed successfully.")
print("Total windows processed:", len(windows))
print("Total decisions:", len(all_decisions))

print("\nALL TESTS PASSED!")
