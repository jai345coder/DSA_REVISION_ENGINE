"""
Automated pytest suite for the DSA Revision Engine ingestion validation layer.

All tests use small in-memory fixtures and mocks:
- No real Groq API requests are made.
- No API key is required.
- No production data files are read or modified.
- No tiktoken dependency is required (prompt tests inject a simple counter).
"""

import copy
import importlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.ingestion.boundary_detector import (
    build_prompt,
    detect_all_windows,
    detect_window_boundaries,
    validate_decisions,
)
from backend.ingestion.chunker import build_candidate_blocks
from backend.ingestion.validation import (
    compute_boundary_fingerprint,
    validate_boundary_coverage,
    validate_candidate_blocks,
    validate_context_windows,
    validate_llm_decisions,
    validate_transcript,
)


# ---------------------------------------------------------------------------
# Shared fixtures (small, predictable inputs reused across test groups)
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_segments():
    """Return a small, valid transcript segment list."""
    return [
        {"start": 0, "text": "Welcome to DSA patterns."},
        {"start": 4, "text": "Today we learn two pointers."},
        {"start": 9, "text": "It reduces nested loops."},
    ]


@pytest.fixture
def sample_blocks():
    """Return three valid, sequential candidate blocks."""
    return [
        {
            "block_id": 1,
            "start_time": 0,
            "end_time": 4,
            "segment_ids": [0, 1],
            "text": "Welcome to DSA patterns. Today we learn two pointers.",
        },
        {
            "block_id": 2,
            "start_time": 9,
            "end_time": 12,
            "segment_ids": [2],
            "text": "It reduces nested loops.",
        },
        {
            "block_id": 3,
            "start_time": 15,
            "end_time": 20,
            "segment_ids": [3],
            "text": "Let us solve a practice problem.",
        },
    ]


@pytest.fixture
def sample_windows(sample_blocks):
    """
    Return two overlapping context windows covering sample_blocks.

    Window 1 evaluates B1_B2, and Window 2 overlaps on block 2 to evaluate B2_B3.
    """
    return [
        {
            "window_id": 1,
            "block_ids": [1, 2],
            "token_count": 20,
            "blocks": [sample_blocks[0], sample_blocks[1]],
            "boundaries": [
                {
                    "boundary_id": "B1_B2",
                    "previous_block_id": 1,
                    "current_block_id": 2,
                }
            ],
        },
        {
            "window_id": 2,
            "block_ids": [2, 3],
            "token_count": 20,
            "blocks": [sample_blocks[1], sample_blocks[2]],
            "boundaries": [
                {
                    "boundary_id": "B2_B3",
                    "previous_block_id": 2,
                    "current_block_id": 3,
                }
            ],
        },
    ]


# ---------------------------------------------------------------------------
# A. Transcript validation tests
# ---------------------------------------------------------------------------

def test_valid_transcript_is_accepted(sample_segments):
    """
    Verify that a normal ordered transcript passes validation.

    All segments contain non-negative start timestamps and non-empty text.
    """
    assert validate_transcript(sample_segments) is True


def test_transcript_allows_equal_consecutive_timestamps():
    """
    Verify that equal consecutive timestamps are allowed.

    Real auto-generated YouTube captions can place two lines at the same second.
    """
    segments = [
        {"start": 5, "text": "First line."},
        {"start": 5, "text": "Second line at same timestamp."},
    ]
    assert validate_transcript(segments) is True


def test_transcript_allows_empty_text_when_configured():
    """
    Verify that allow_empty_text=True lets empty lines pass when needed.

    By default empty lines are rejected, so callers must opt in explicitly.
    """
    segments = [
        {"start": 0, "text": "Intro"},
        {"start": 2, "text": "   "},
    ]
    assert validate_transcript(segments, allow_empty_text=True) is True


@pytest.mark.parametrize(
    "bad_segments, expected_message",
    [
        ([], "non-empty list"),
        (None, "non-empty list"),
        ("not a list", "non-empty list"),
        (["not a dict"], "dictionary"),
        ([{"start": 0}], "missing 'start' or 'text'"),
        ([{"text": "no start"}], "missing 'start' or 'text'"),
        ([{"start": -1, "text": "negative"}], "invalid start time"),
        ([{"start": True, "text": "bool is not time"}], "invalid start time"),
        ([{"start": "10", "text": "string time"}], "invalid start time"),
        ([{"start": float("nan"), "text": "nan"}], "invalid start time"),
        ([{"start": float("inf"), "text": "inf"}], "invalid start time"),
        ([{"start": 0, "text": 123}], "must be a string"),
        ([{"start": 0, "text": "   "}], "empty text"),
        (
            [{"start": 10, "text": "later"}, {"start": 5, "text": "earlier"}],
            "earlier than previous",
        ),
    ],
)
def test_invalid_transcript_is_rejected(bad_segments, expected_message):
    """
    Verify that malformed, empty, or unordered transcripts raise ValueError.

    Covers empty inputs, missing fields, invalid types (including bool/NaN/inf),
    empty text, negative timestamps, and backwards timestamp order.
    """
    with pytest.raises(ValueError, match=expected_message):
        validate_transcript(bad_segments)


# ---------------------------------------------------------------------------
# B. Candidate block validation tests
# ---------------------------------------------------------------------------

def test_valid_candidate_blocks_with_chunker_output(sample_segments):
    """
    Verify that blocks built by build_candidate_blocks pass validation.

    Also confirms timestamp semantics honestly: end_time equals the final
    segment's start timestamp because raw transcripts lack end times.
    """
    blocks = build_candidate_blocks(sample_segments, max_chars=500, max_gap=10)

    assert validate_candidate_blocks(
        blocks,
        segments=sample_segments,
        max_chars=500,
        video_id="vid_001",
    ) is True

    # The final block's end_time matches the last segment's start (9),
    # not an invented duration.
    assert blocks[-1]["end_time"] == sample_segments[-1]["start"]


def test_candidate_blocks_handle_skipped_empty_segments():
    """
    Verify that skipped empty transcript segments do not trigger false errors.

    chunker.py intentionally drops blank lines, so validation should compare
    against non-empty source segments only.
    """
    segments = [
        {"start": 0, "text": "Hello world."},
        {"start": 2, "text": "   "},
        {"start": 4, "text": "Next sentence."},
    ]
    blocks = build_candidate_blocks(segments)

    assert validate_candidate_blocks(blocks, segments=segments) is True


@pytest.mark.parametrize(
    "bad_blocks, expected_message",
    [
        ([], "non-empty list"),
        ([{"block_id": 1}], "missing required fields"),
        (
            [{
                "block_id": 0,
                "start_time": 0,
                "end_time": 5,
                "segment_ids": [0],
                "text": "Zero id",
            }],
            "invalid block_id",
        ),
        (
            [{
                "block_id": True,
                "start_time": 0,
                "end_time": 5,
                "segment_ids": [0],
                "text": "Bool id",
            }],
            "invalid block_id",
        ),
        (
            [{
                "block_id": 1,
                "start_time": 10,
                "end_time": 5,
                "segment_ids": [0],
                "text": "Reversed times",
            }],
            "greater than end_time",
        ),
        (
            [{
                "block_id": 1,
                "start_time": 0,
                "end_time": 5,
                "segment_ids": [],
                "text": "No segment refs",
            }],
            "non-empty list",
        ),
        (
            [{
                "block_id": 1,
                "start_time": 0,
                "end_time": 5,
                "segment_ids": [1, 1],
                "text": "Duplicate seg id",
            }],
            "duplicated or out of order",
        ),
        (
            [{
                "block_id": 1,
                "start_time": 0,
                "end_time": 5,
                "segment_ids": [0],
                "text": "   ",
            }],
            "non-empty text",
        ),
    ],
)
def test_invalid_candidate_blocks_are_rejected(bad_blocks, expected_message):
    """
    Verify that invalid candidate block structures are rejected.

    Covers empty block list, missing metadata, invalid IDs, reversed
    timestamps, missing/duplicate segment references, and blank text.
    """
    with pytest.raises(ValueError, match=expected_message):
        validate_candidate_blocks(bad_blocks)


def test_candidate_blocks_reject_duplicate_block_ids_and_order_errors(sample_blocks):
    """
    Verify duplicate block IDs and backwards block timestamps are rejected.
    """
    duplicate_id_blocks = copy.deepcopy(sample_blocks[:2])
    duplicate_id_blocks[1]["block_id"] = 1
    with pytest.raises(ValueError, match="Duplicate block_id"):
        validate_candidate_blocks(duplicate_id_blocks)

    reversed_order_blocks = copy.deepcopy(sample_blocks[:2])
    reversed_order_blocks[1]["start_time"] = 0
    reversed_order_blocks[1]["end_time"] = 1
    # Ensure previous block starts strictly later so order violation is hit.
    reversed_order_blocks[0]["start_time"] = 5
    reversed_order_blocks[0]["end_time"] = 6
    with pytest.raises(ValueError, match="earlier than previous block"):
        validate_candidate_blocks(reversed_order_blocks)


def test_candidate_blocks_reject_oversized_block_and_lost_segment(sample_segments):
    """
    Verify max_chars enforcement and lost/mismatched transcript content checks.
    """
    blocks = build_candidate_blocks(sample_segments, max_chars=500, max_gap=10)

    # An explicit small max_chars limit should flag the oversized block.
    with pytest.raises(ValueError, match="exceeds max_chars"):
        validate_candidate_blocks(blocks, max_chars=10)

    # Dropping a source segment ID should fail the coverage check.
    incomplete_blocks = copy.deepcopy(blocks)
    incomplete_blocks[0]["segment_ids"] = [0]
    incomplete_blocks[0]["text"] = sample_segments[0]["text"]
    with pytest.raises(ValueError, match="do not cover all non-empty"):
        validate_candidate_blocks(incomplete_blocks, segments=sample_segments)


def test_candidate_blocks_check_video_id_consistency(sample_blocks):
    """
    Verify mismatched video_id metadata on a block is rejected.
    """
    blocks = copy.deepcopy(sample_blocks[:1])
    blocks[0]["video_id"] = "video_A"

    with pytest.raises(ValueError, match="does not match expected video_id"):
        validate_candidate_blocks(blocks, video_id="video_B")


# ---------------------------------------------------------------------------
# C. Context window validation tests
# ---------------------------------------------------------------------------

def test_valid_context_windows_pass_with_prompt_budget(sample_blocks, sample_windows):
    """
    Verify valid overlapping windows pass structure, coverage, and prompt budget.

    Uses a lightweight word-based token counter so tests do not require tiktoken.
    """
    simple_counter = lambda text: len(text.split())

    # Compute the real max prompt token count across windows so the budget is tight.
    max_words = max(
        simple_counter(build_prompt("Test Video", w))
        for w in sample_windows
    )

    assert validate_context_windows(
        sample_windows,
        blocks=sample_blocks,
        max_prompt_tokens=max_words,
        token_counter=simple_counter,
        prompt_builder=build_prompt,
        video_title="Test Video",
    ) is True


def test_context_windows_reject_prompt_exceeding_budget(sample_blocks, sample_windows):
    """
    Verify prompt token validation counts the FULL prompt, not just block text.

    Each window has only ~10 words of transcript text, but the formatted prompt
    with instructions and JSON metadata is much larger, so a budget of 30 words
    must fail even though raw block text fits easily.
    """
    simple_counter = lambda text: len(text.split())

    with pytest.raises(ValueError, match="prompt exceeds token budget"):
        validate_context_windows(
            sample_windows,
            blocks=sample_blocks,
            max_prompt_tokens=30,
            token_counter=simple_counter,
            prompt_builder=build_prompt,
            video_title="Test Video",
        )


def test_context_windows_require_counter_and_builder_for_budget(sample_windows):
    """
    Verify max_prompt_tokens cannot be set without both helper callables.

    This prevents silently falling back to text-only token counting.
    """
    with pytest.raises(ValueError, match="Both token_counter and prompt_builder"):
        validate_context_windows(sample_windows, max_prompt_tokens=550)


def test_context_windows_reject_empty_and_malformed_inputs(sample_blocks, sample_windows):
    """
    Verify empty windows, missing fields, and mismatched block_ids are rejected.
    """
    with pytest.raises(ValueError, match="non-empty list"):
        validate_context_windows([])

    bad_window = copy.deepcopy(sample_windows[:1])
    bad_window[0]["block_ids"] = [1, 3]
    with pytest.raises(ValueError, match="block_ids do not match"):
        validate_context_windows(bad_window)

    # A single-block window when multiple blocks exist cannot judge any boundary.
    single_block_window = [{
        "window_id": 1,
        "block_ids": [1],
        "token_count": 10,
        "blocks": [sample_blocks[0]],
        "boundaries": [],
    }]
    with pytest.raises(ValueError, match="fewer than 2 blocks"):
        validate_context_windows(single_block_window, blocks=sample_blocks)


def test_context_windows_reject_duplicate_and_non_adjacent_boundaries(
    sample_blocks, sample_windows
):
    """
    Verify overlapping windows cannot duplicate a boundary or skip a block.
    """
    duplicate_windows = copy.deepcopy(sample_windows)
    duplicate_windows[1]["blocks"] = [sample_blocks[0], sample_blocks[1]]
    duplicate_windows[1]["block_ids"] = [1, 2]
    duplicate_windows[1]["boundaries"] = [
        {"boundary_id": "B1_B2", "previous_block_id": 1, "current_block_id": 2}
    ]
    with pytest.raises(ValueError, match="Duplicate boundary IDs"):
        validate_context_windows(duplicate_windows, blocks=sample_blocks)

    skipped_block_window = [{
        "window_id": 1,
        "block_ids": [1, 3],
        "token_count": 10,
        "blocks": [sample_blocks[0], sample_blocks[2]],
        "boundaries": [
            {"boundary_id": "B1_B3", "previous_block_id": 1, "current_block_id": 3}
        ],
    }]
    with pytest.raises(ValueError, match="not sequential/adjacent"):
        validate_context_windows(skipped_block_window, blocks=sample_blocks)


# ---------------------------------------------------------------------------
# D. LLM response validation tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["CONTINUE", "SPLIT_BEFORE", "UNCERTAIN"])
def test_validate_llm_decisions_accepts_all_valid_labels(sample_windows, label):
    """
    Verify that each supported boundary label is accepted and returned unchanged.
    """
    window = sample_windows[0]
    response = {
        "decisions": [
            {
                "boundary_id": "B1_B2",
                "decision": label,
                "reason": "Clear teaching transition.",
            }
        ]
    }

    result = validate_llm_decisions(response, window)
    assert len(result) == 1
    assert result[0]["decision"] == label

    # boundary_detector.validate_decisions delegates to the same shared logic.
    assert validate_decisions(response, window) == result


@pytest.mark.parametrize(
    "bad_response, expected_message",
    [
        ("not json dict", "JSON object"),
        (None, "JSON object"),
        ({}, "Missing or invalid 'decisions' list"),
        ({"decisions": "not a list"}, "Missing or invalid 'decisions' list"),
        ({"decisions": ["not a dict"]}, "must be a JSON object"),
        (
            {"decisions": [{"boundary_id": 123, "decision": "CONTINUE", "reason": "ok"}]},
            "Invalid boundary_id",
        ),
        (
            {"decisions": [{"boundary_id": " B1_B2 ", "decision": "CONTINUE", "reason": "ok"}]},
            "Invalid boundary_id",
        ),
        # Lowercase must NOT be silently coerced to uppercase.
        (
            {"decisions": [{"boundary_id": "B1_B2", "decision": "continue", "reason": "ok"}]},
            "Invalid decision",
        ),
        (
            {"decisions": [{"boundary_id": "B1_B2", "decision": "MERGE", "reason": "ok"}]},
            "Invalid decision",
        ),
        (
            {"decisions": [{"boundary_id": "B1_B2", "decision": "CONTINUE", "reason": "   "}]},
            "Missing or empty reason",
        ),
        (
            {"decisions": [{"boundary_id": "B1_B2", "decision": "CONTINUE"}]},
            "Missing or empty reason",
        ),
        (
            {"decisions": []},
            "Missing: \\['B1_B2'\\]",
        ),
        (
            {
                "decisions": [
                    {"boundary_id": "B1_B2", "decision": "CONTINUE", "reason": "a"},
                    {"boundary_id": "B1_B2", "decision": "SPLIT_BEFORE", "reason": "b"},
                ]
            },
            "Duplicate boundary IDs",
        ),
        (
            {
                "decisions": [
                    {"boundary_id": "B1_B2", "decision": "CONTINUE", "reason": "a"},
                    {"boundary_id": "B9_B10", "decision": "CONTINUE", "reason": "extra"},
                ]
            },
            "Unexpected: \\['B9_B10'\\]",
        ),
    ],
)
def test_validate_llm_decisions_rejects_invalid_responses(
    sample_windows, bad_response, expected_message
):
    """
    Verify malformed, incomplete, duplicate, or unexpected LLM responses fail strictly.
    """
    with pytest.raises(ValueError, match=expected_message):
        validate_llm_decisions(bad_response, sample_windows[0])


# ---------------------------------------------------------------------------
# E. Boundary coverage validation tests
# ---------------------------------------------------------------------------

def test_validate_boundary_coverage_accepts_exact_match():
    """
    Verify complete one-to-one coverage passes regardless of ordering.
    """
    assert validate_boundary_coverage(
        ["B1_B2", "B2_B3"],
        ["B2_B3", "B1_B2"],
    ) is True


@pytest.mark.parametrize(
    "expected, received, expected_message",
    [
        ("B1_B2", ["B1_B2"], "not a string"),
        (["B1_B2"], "B1_B2", "not a string"),
        (["B1_B2", "B1_B2"], ["B1_B2"], "Duplicate boundary IDs in expected_ids"),
        (["B1_B2"], ["B1_B2", "B1_B2"], "Duplicate boundary IDs detected"),
        (["B1_B2", "B2_B3"], ["B1_B2"], "Missing: \\['B2_B3'\\]"),
        (["B1_B2"], ["B1_B2", "B2_B3"], "Unexpected: \\['B2_B3'\\]"),
        (["B1_B2"], [""], "invalid boundary ID"),
    ],
)
def test_validate_boundary_coverage_rejects_mismatches(
    expected, received, expected_message
):
    """
    Verify duplicate, missing, unexpected, or improperly typed ID sets fail.
    """
    with pytest.raises(ValueError, match=expected_message):
        validate_boundary_coverage(expected, received)


# ---------------------------------------------------------------------------
# F. Mocked Groq / boundary_detector orchestration tests
# ---------------------------------------------------------------------------

def _make_fake_groq_client(content):
    """Create a minimal mock matching Groq's chat.completions.create response shape."""
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    return mock_client


def test_detect_window_boundaries_with_mocked_groq(sample_windows):
    """
    Verify detect_window_boundaries parses and validates a mocked Groq response.

    No real network call or API key is used.
    """
    payload = json.dumps({
        "decisions": [
            {
                "boundary_id": "B1_B2",
                "decision": "CONTINUE",
                "reason": "Same introductory explanation.",
            }
        ]
    })

    with patch(
        "backend.ingestion.boundary_detector.get_groq_client",
        return_value=_make_fake_groq_client(payload),
    ):
        decisions = detect_window_boundaries("Demo Video", sample_windows[0])

    assert decisions == [
        {
            "boundary_id": "B1_B2",
            "decision": "CONTINUE",
            "reason": "Same introductory explanation.",
        }
    ]


def test_detect_window_boundaries_rejects_empty_and_invalid_json(sample_windows):
    """
    Verify empty LLM content and invalid JSON both raise clear ValueErrors.
    """
    with patch(
        "backend.ingestion.boundary_detector.get_groq_client",
        return_value=_make_fake_groq_client(""),
    ):
        with pytest.raises(ValueError, match="Empty LLM response"):
            detect_window_boundaries("Demo Video", sample_windows[0])

    with patch(
        "backend.ingestion.boundary_detector.get_groq_client",
        return_value=_make_fake_groq_client("{not valid json"),
    ):
        with pytest.raises(ValueError, match="Invalid JSON returned"):
            detect_window_boundaries("Demo Video", sample_windows[0])


def test_detect_all_windows_checks_full_cross_window_coverage(sample_windows):
    """
    Verify detect_all_windows enforces exact coverage across merged windows.

    Tests valid merging, missing decision across windows, duplicate decision
    across windows, and unexpected decision IDs.
    """
    def fake_valid(video_title, window):
        return [
            {
                "boundary_id": b["boundary_id"],
                "decision": "CONTINUE",
                "reason": "Mock decision.",
            }
            for b in window["boundaries"]
        ]

    with patch(
        "backend.ingestion.boundary_detector.detect_window_boundaries",
        side_effect=fake_valid,
    ):
        all_decisions = detect_all_windows("Demo Video", sample_windows)
    assert [d["boundary_id"] for d in all_decisions] == ["B1_B2", "B2_B3"]

    # Missing decision on window 2 should fail final cross-window coverage.
    with patch(
        "backend.ingestion.boundary_detector.detect_window_boundaries",
        side_effect=[fake_valid("Demo Video", sample_windows[0]), []],
    ):
        with pytest.raises(ValueError, match="Missing: \\['B2_B3'\\]"):
            detect_all_windows("Demo Video", sample_windows)

    # Duplicate decision across windows should fail final coverage.
    with patch(
        "backend.ingestion.boundary_detector.detect_window_boundaries",
        side_effect=[
            fake_valid("Demo Video", sample_windows[0]),
            fake_valid("Demo Video", sample_windows[0]),
        ],
    ):
        with pytest.raises(ValueError, match="Duplicate boundary IDs"):
            detect_all_windows("Demo Video", sample_windows)

    # Unexpected boundary returned from a window should fail final coverage.
    with patch(
        "backend.ingestion.boundary_detector.detect_window_boundaries",
        side_effect=[
            fake_valid("Demo Video", sample_windows[0]),
            [{"boundary_id": "B99_B100", "decision": "CONTINUE", "reason": "Wrong"}],
        ],
    ):
        with pytest.raises(ValueError, match="Unexpected: \\['B99_B100'\\]"):
            detect_all_windows("Demo Video", sample_windows)


def test_detect_all_windows_fails_fast_on_duplicate_input_boundaries(sample_windows):
    """
    Verify duplicate boundaries in input windows fail BEFORE calling the LLM.
    """
    bad_windows = copy.deepcopy(sample_windows)
    bad_windows[1]["boundaries"] = [
        {"boundary_id": "B1_B2", "previous_block_id": 1, "current_block_id": 2}
    ]

    with patch(
        "backend.ingestion.boundary_detector.detect_window_boundaries"
    ) as mock_detect:
        with pytest.raises(ValueError, match="Duplicate boundary IDs"):
            detect_all_windows("Demo Video", bad_windows)

    # Confirms zero LLM requests were made for invalid windows.
    mock_detect.assert_not_called()


# ---------------------------------------------------------------------------
# G. Stale-result fingerprint and import-safety tests
# ---------------------------------------------------------------------------

def test_compute_boundary_fingerprint_is_deterministic_and_sensitive(sample_blocks):
    """
    Verify the fingerprint stays identical for identical inputs and changes
    whenever video_id, model_name, prompt_version, or block text changes.
    """
    base = compute_boundary_fingerprint(
        video_id="vid_001",
        blocks=sample_blocks,
        model_name="openai/gpt-oss-20b",
        prompt_version="v1",
    )
    same = compute_boundary_fingerprint(
        video_id="vid_001",
        blocks=copy.deepcopy(sample_blocks),
        model_name="openai/gpt-oss-20b",
        prompt_version="v1",
    )
    assert base == same
    assert len(base) == 64

    # Changing any key input must produce a different fingerprint.
    changed_text = copy.deepcopy(sample_blocks)
    changed_text[0]["text"] += " Updated."
    assert compute_boundary_fingerprint(
        "vid_001", changed_text, "openai/gpt-oss-20b", "v1"
    ) != base
    assert compute_boundary_fingerprint(
        "vid_002", sample_blocks, "openai/gpt-oss-20b", "v1"
    ) != base
    assert compute_boundary_fingerprint(
        "vid_001", sample_blocks, "other-model", "v1"
    ) != base
    assert compute_boundary_fingerprint(
        "vid_001", sample_blocks, "openai/gpt-oss-20b", "v2"
    ) != base


def test_transcript_parser_import_has_no_side_effects(capsys):
    """
    Verify importing/reloading transcript_parser does not print or read data files.

    Previously lines 177-182 sat outside if __name__ == "__main__": and ran on import.
    """
    import backend.ingestion.transcript_parser as tp

    importlib.reload(tp)
    captured = capsys.readouterr()
    assert captured.out == ""
