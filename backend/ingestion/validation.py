"""
Shared validation helpers for the DSA Revision Engine ingestion pipeline.

Covers the pipeline stages that currently exist:
1. Transcript segment validation
2. Candidate block validation
3. Context window and prompt token budget validation
4. Single-window LLM decision validation
5. Cross-window boundary coverage validation
6. Lightweight input fingerprinting for stale-result detection

Note on timestamps:
    Raw transcript files in this project contain only start timestamps
    (for example ``[01:12]``), with no segment end time or duration.
    Because of that, candidate block ``end_time`` currently stores the
    ``start`` timestamp of the block's final segment rather than the
    true end of that spoken line. Validators below treat ``start_time``
    and ``end_time`` accordingly without inventing fake end times.
"""

import hashlib
import json
import math


# Exact boundary labels accepted from the LLM.
# Using frozenset prevents accidental modification at runtime.
VALID_DECISIONS = frozenset({
    "CONTINUE",
    "SPLIT_BEFORE",
    "UNCERTAIN",
})


def _is_valid_number(value):
    """
    Return True if value is a finite int or float (and not a bool).

    In Python, bool is a subclass of int, so isinstance(True, int) is True.
    This helper rejects booleans as well as NaN and infinite floats.
    """
    if isinstance(value, bool):
        return False

    return isinstance(value, (int, float)) and math.isfinite(value)


def _is_non_negative_int(value):
    """Return True if value is an integer >= 0 (excluding bool)."""
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _is_non_empty_string(value):
    """Return True if value is a string containing non-whitespace text."""
    return isinstance(value, str) and bool(value.strip())


def _build_boundary_id(previous_block_id, current_block_id):
    """Build the standard boundary identifier for two adjacent blocks."""
    return f"B{previous_block_id}_B{current_block_id}"


def _extract_id_list(ids, label):
    """
    Convert an iterable of boundary IDs into a validated list of strings.

    Rejects bare strings/bytes because iterating over a string splits it
    into single characters, which would silently hide a caller mistake.
    """
    if isinstance(ids, (str, bytes)):
        raise ValueError(f"{label} must be a collection of IDs, not a string.")

    try:
        id_list = list(ids)
    except TypeError as error:
        raise ValueError(f"{label} must be iterable.") from error

    for item in id_list:
        if not _is_non_empty_string(item):
            raise ValueError(
                f"{label} contains an invalid boundary ID: {item!r}"
            )

    return id_list


def validate_transcript(segments, allow_empty_text=False):
    """
    Validate parsed transcript segments for a single video.

    Args:
        segments: List of segment dicts, each expected to have
            ``start`` (finite number >= 0) and ``text`` (str).
            Raw transcripts provide start timestamps only (no end time).
        allow_empty_text: When False (default), reject segments whose
            text is empty or whitespace-only.

    Returns:
        True if all segments are valid and ordered by timestamp.

    Raises:
        ValueError: If the transcript is empty, a segment is malformed,
            a field has the wrong type, or timestamps go backwards.
    """
    if not isinstance(segments, list) or not segments:
        raise ValueError("Transcript segments must be a non-empty list.")

    previous_start = None

    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(
                f"Segment at index {index} must be a dictionary."
            )

        if "start" not in segment or "text" not in segment:
            raise ValueError(
                f"Segment at index {index} is missing 'start' or 'text'."
            )

        start = segment["start"]
        text = segment["text"]

        if not _is_valid_number(start) or start < 0:
            raise ValueError(
                f"Segment at index {index} has invalid start time: {start!r}"
            )

        if not isinstance(text, str):
            raise ValueError(
                f"Segment at index {index} text must be a string."
            )

        if not allow_empty_text and not text.strip():
            raise ValueError(
                f"Segment at index {index} has empty text."
            )

        # Equal timestamps can occur in real auto-captions, so only
        # strictly decreasing timestamps are treated as out of order.
        if previous_start is not None and start < previous_start:
            raise ValueError(
                f"Segment at index {index} timestamp ({start}) is earlier "
                f"than previous timestamp ({previous_start})."
            )

        previous_start = start

    return True


def validate_candidate_blocks(
    blocks,
    segments=None,
    max_chars=None,
    video_id=None,
):
    """
    Validate candidate blocks produced from a video's transcript segments.

    Each block is expected to contain ``block_id``, ``start_time``,
    ``end_time``, ``segment_ids``, and ``text``. Note that ``end_time``
    currently equals the final segment's ``start`` timestamp because the
    raw transcripts do not include segment durations or end times.

    Args:
        blocks: Non-empty list of candidate block dicts.
        segments: Optional original transcript segments. When provided,
            verifies no non-empty segment was lost and block text matches
            its referenced source segments.
        max_chars: Optional maximum allowed character length per block.
            Use this to catch oversized blocks explicitly.
        video_id: Optional video identifier. When provided, must be a
            non-empty string and match any ``video_id`` stored on blocks.

    Returns:
        True if all candidate blocks satisfy every check.

    Raises:
        ValueError: If any block is invalid, duplicated, out of order,
            oversized, or inconsistent with the source segments.
    """
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Candidate blocks must be a non-empty list.")

    if video_id is not None and not _is_non_empty_string(video_id):
        raise ValueError("video_id must be a non-empty string.")

    if max_chars is not None and (not _is_non_negative_int(max_chars) or max_chars == 0):
        raise ValueError("max_chars must be a positive integer.")

    required_keys = {
        "block_id",
        "start_time",
        "end_time",
        "segment_ids",
        "text",
    }

    seen_block_ids = set()
    used_segment_ids = []
    previous_block_start = None
    previous_segment_id = -1

    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"Block at index {index} must be a dictionary.")

        missing_keys = required_keys - set(block.keys())
        if missing_keys:
            raise ValueError(
                f"Block at index {index} is missing required fields: "
                f"{sorted(missing_keys)}"
            )

        block_id = block["block_id"]
        is_valid_id = (
            (_is_non_negative_int(block_id) and block_id > 0)
            or _is_non_empty_string(block_id)
        )
        if not is_valid_id:
            raise ValueError(
                f"Block at index {index} has invalid block_id: {block_id!r}"
            )

        # Normalize to string for duplicate detection so 1 and "1" collide cleanly
        # only if mixed unexpectedly; exact value uniqueness is checked directly.
        if block_id in seen_block_ids:
            raise ValueError(f"Duplicate block_id detected: {block_id!r}")
        seen_block_ids.add(block_id)

        if video_id is not None and "video_id" in block:
            if block["video_id"] != video_id:
                raise ValueError(
                    f"Block {block_id!r} video_id ({block['video_id']!r}) "
                    f"does not match expected video_id ({video_id!r})."
                )

        start_time = block["start_time"]
        end_time = block["end_time"]

        if not _is_valid_number(start_time) or start_time < 0:
            raise ValueError(
                f"Block {block_id!r} has invalid start_time: {start_time!r}"
            )

        if not _is_valid_number(end_time) or end_time < 0:
            raise ValueError(
                f"Block {block_id!r} has invalid end_time: {end_time!r}"
            )

        if start_time > end_time:
            raise ValueError(
                f"Block {block_id!r} start_time ({start_time}) is greater "
                f"than end_time ({end_time})."
            )

        if previous_block_start is not None and start_time < previous_block_start:
            raise ValueError(
                f"Block {block_id!r} start_time ({start_time}) is earlier "
                f"than previous block start_time ({previous_block_start})."
            )
        previous_block_start = start_time

        text = block["text"]
        if not _is_non_empty_string(text):
            raise ValueError(f"Block {block_id!r} must have non-empty text.")

        if max_chars is not None and len(text) > max_chars:
            raise ValueError(
                f"Block {block_id!r} exceeds max_chars ({len(text)} > {max_chars})."
            )

        segment_ids = block["segment_ids"]
        if not isinstance(segment_ids, list) or not segment_ids:
            raise ValueError(
                f"Block {block_id!r} segment_ids must be a non-empty list."
            )

        # Segment IDs must increase strictly both inside a block and from
        # one block to the next so no segment is duplicated or reordered.
        for seg_id in segment_ids:
            if not _is_non_negative_int(seg_id):
                raise ValueError(
                    f"Block {block_id!r} contains invalid segment_id: {seg_id!r}"
                )

            if seg_id <= previous_segment_id:
                raise ValueError(
                    f"Block {block_id!r} segment_id ({seg_id}) is duplicated "
                    f"or out of order."
                )

            previous_segment_id = seg_id
            used_segment_ids.append(seg_id)

        if segments is not None:
            if not isinstance(segments, list):
                raise ValueError("segments must be a list when provided.")

            # Verify every referenced segment exists and the block text matches
            # the joined source text (ignoring surrounding whitespace).
            expected_parts = []
            for seg_id in segment_ids:
                if seg_id >= len(segments):
                    raise ValueError(
                        f"Block {block_id!r} references missing segment_id: {seg_id}"
                    )
                expected_parts.append(segments[seg_id]["text"].strip())

            expected_text = " ".join(part for part in expected_parts if part)
            if text.strip() != expected_text:
                raise ValueError(
                    f"Block {block_id!r} text does not match its source segments."
                )

    if segments is not None:
        # Chunker intentionally skips empty/whitespace-only segments, so we
        # compare against the non-empty segment indices only.
        non_empty_indices = [
            idx for idx, seg in enumerate(segments)
            if isinstance(seg, dict)
            and isinstance(seg.get("text"), str)
            and seg["text"].strip()
        ]
        if used_segment_ids != non_empty_indices:
            missing = sorted(set(non_empty_indices) - set(used_segment_ids))
            extra = sorted(set(used_segment_ids) - set(non_empty_indices))
            raise ValueError(
                f"Candidate blocks do not cover all non-empty transcript "
                f"segments. Missing: {missing}, Extra: {extra}"
            )

    return True


def validate_boundary_coverage(expected_ids, received_ids):
    """
    Verify that every expected boundary has exactly one decision.

    Args:
        expected_ids: Iterable of expected boundary ID strings.
        received_ids: Iterable of boundary ID strings produced by windows
            or returned by the LLM.

    Returns:
        True if there are no duplicates, no missing IDs, and no unexpected IDs.

    Raises:
        ValueError: If inputs are invalid or any boundary is duplicated,
            missing, or unexpected.
    """
    expected_list = _extract_id_list(expected_ids, "expected_ids")
    received_list = _extract_id_list(received_ids, "received_ids")

    expected_set = set(expected_list)
    if len(expected_list) != len(expected_set):
        raise ValueError("Duplicate boundary IDs in expected_ids.")

    received_set = set(received_list)
    if len(received_list) != len(received_set):
        # Find exact duplicates to make debugging easier.
        seen = set()
        duplicates = []
        for bid in received_list:
            if bid in seen and bid not in duplicates:
                duplicates.append(bid)
            seen.add(bid)
        raise ValueError(
            f"Duplicate boundary IDs detected: {duplicates}"
        )

    missing = sorted(expected_set - received_set)
    unexpected = sorted(received_set - expected_set)

    if missing or unexpected:
        raise ValueError(
            f"Boundary coverage mismatch. Missing: {missing}, "
            f"Unexpected: {unexpected}"
        )

    return True


def validate_context_windows(
    windows,
    blocks=None,
    max_prompt_tokens=None,
    token_counter=None,
    prompt_builder=None,
    video_title="",
):
    """
    Validate context windows generated from candidate blocks.

    Checks window structure, block ordering, adjacent boundary records,
    cross-window duplicate boundaries, and (optionally) the **actual
    prompt token count** rather than raw transcript text tokens alone.

    Args:
        windows: Non-empty list of context window dicts.
        blocks: Optional full list of candidate blocks. When provided,
            verifies block ordering and complete boundary coverage.
        max_prompt_tokens: Optional maximum allowed tokens for the full
            formatted LLM prompt built for each window.
        token_counter: Callable ``(text: str) -> int`` required when
            ``max_prompt_tokens`` is set. Kept injectable so unit tests
            do not depend on tiktoken being installed.
        prompt_builder: Callable ``(video_title: str, window: dict) -> str``
            required when ``max_prompt_tokens`` is set so the real prompt
            overhead (instructions + JSON wrapper) is included in the count.
        video_title: Video title passed to ``prompt_builder``.

    Returns:
        True if all context windows are valid.

    Raises:
        ValueError: If any window is malformed, out of order, duplicates
            or misses a boundary, or exceeds ``max_prompt_tokens``.
    """
    if not isinstance(windows, list) or not windows:
        raise ValueError("Context windows must be a non-empty list.")

    if max_prompt_tokens is not None:
        if not _is_non_negative_int(max_prompt_tokens) or max_prompt_tokens == 0:
            raise ValueError("max_prompt_tokens must be a positive integer.")
        if not callable(token_counter) or not callable(prompt_builder):
            raise ValueError(
                "Both token_counter and prompt_builder are required when "
                "max_prompt_tokens is set so full prompt tokens are checked."
            )

    block_positions = None
    expected_boundary_ids = None
    if blocks is not None:
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("blocks must be a non-empty list when provided.")

        block_positions = {}
        for pos, block in enumerate(blocks):
            if not isinstance(block, dict) or "block_id" not in block:
                raise ValueError(f"Block at index {pos} is missing 'block_id'.")
            block_positions[block["block_id"]] = pos

        expected_boundary_ids = [
            _build_boundary_id(blocks[i - 1]["block_id"], blocks[i]["block_id"])
            for i in range(1, len(blocks))
        ]

    required_window_keys = {
        "window_id",
        "block_ids",
        "token_count",
        "blocks",
        "boundaries",
    }

    seen_window_ids = set()
    all_boundary_ids = []

    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            raise ValueError(f"Window at index {index} must be a dictionary.")

        missing_keys = required_window_keys - set(window.keys())
        if missing_keys:
            raise ValueError(
                f"Window at index {index} is missing required fields: "
                f"{sorted(missing_keys)}"
            )

        window_id = window["window_id"]
        is_valid_id = (
            (_is_non_negative_int(window_id) and window_id > 0)
            or _is_non_empty_string(window_id)
        )
        if not is_valid_id:
            raise ValueError(
                f"Window at index {index} has invalid window_id: {window_id!r}"
            )

        if window_id in seen_window_ids:
            raise ValueError(f"Duplicate window_id detected: {window_id!r}")
        seen_window_ids.add(window_id)

        if not _is_non_negative_int(window["token_count"]):
            raise ValueError(
                f"Window {window_id!r} has invalid token_count: "
                f"{window['token_count']!r}"
            )

        window_blocks = window["blocks"]
        if not isinstance(window_blocks, list) or not window_blocks:
            raise ValueError(
                f"Window {window_id!r} must contain a non-empty 'blocks' list."
            )

        # When there are at least two total blocks, a single-block window
        # cannot evaluate any boundary and indicates a windowing bug.
        if blocks is not None and len(blocks) >= 2 and len(window_blocks) < 2:
            raise ValueError(
                f"Window {window_id!r} has fewer than 2 blocks even though "
                f"there are {len(blocks)} total blocks."
            )

        extracted_ids = []
        previous_pos = -1
        for block in window_blocks:
            if not isinstance(block, dict) or "block_id" not in block or "text" not in block:
                raise ValueError(
                    f"Window {window_id!r} contains a malformed block."
                )
            if not _is_non_empty_string(block["text"]):
                raise ValueError(
                    f"Window {window_id!r} contains a block with empty text."
                )
            bid = block["block_id"]
            if block_positions is not None:
                if bid not in block_positions:
                    raise ValueError(
                        f"Window {window_id!r} contains unknown block_id: {bid!r}"
                    )
                pos = block_positions[bid]
                # Adjacent blocks inside a window must stay strictly consecutive
                # in the original transcript block list.
                if previous_pos != -1 and pos != previous_pos + 1:
                    raise ValueError(
                        f"Window {window_id!r} blocks are not sequential/adjacent "
                        f"at block_id {bid!r}."
                    )
                previous_pos = pos
            extracted_ids.append(bid)

        if window["block_ids"] != extracted_ids:
            raise ValueError(
                f"Window {window_id!r} block_ids do not match its blocks list."
            )

        boundaries = window["boundaries"]
        if not isinstance(boundaries, list):
            raise ValueError(
                f"Window {window_id!r} boundaries must be a list."
            )

        expected_window_boundaries = [
            (
                _build_boundary_id(extracted_ids[i - 1], extracted_ids[i]),
                extracted_ids[i - 1],
                extracted_ids[i],
            )
            for i in range(1, len(extracted_ids))
        ]

        if len(boundaries) != len(expected_window_boundaries):
            raise ValueError(
                f"Window {window_id!r} has {len(boundaries)} boundaries, "
                f"expected {len(expected_window_boundaries)}."
            )

        for boundary, (exp_id, exp_prev, exp_curr) in zip(
            boundaries, expected_window_boundaries
        ):
            if not isinstance(boundary, dict):
                raise ValueError(
                    f"Window {window_id!r} contains a non-dict boundary."
                )

            if (
                boundary.get("boundary_id") != exp_id
                or boundary.get("previous_block_id") != exp_prev
                or boundary.get("current_block_id") != exp_curr
            ):
                raise ValueError(
                    f"Window {window_id!r} boundary mismatch: got {boundary!r}, "
                    f"expected {exp_id} ({exp_prev} -> {exp_curr})."
                )

            all_boundary_ids.append(exp_id)

        if max_prompt_tokens is not None:
            prompt_text = prompt_builder(video_title, window)
            prompt_tokens = token_counter(prompt_text)
            if prompt_tokens > max_prompt_tokens:
                raise ValueError(
                    f"Window {window_id!r} prompt exceeds token budget "
                    f"({prompt_tokens} > {max_prompt_tokens})."
                )

    # Check for duplicate boundaries across windows even when `blocks` is omitted.
    if len(all_boundary_ids) != len(set(all_boundary_ids)):
        raise ValueError("Duplicate boundary IDs detected across windows.")

    if expected_boundary_ids is not None:
        validate_boundary_coverage(expected_boundary_ids, all_boundary_ids)

    return True


def validate_llm_decisions(response_data, window):
    """
    Validate the parsed JSON response from the LLM for one context window.

    Args:
        response_data: Parsed JSON payload (expected dict with ``decisions`` list).
        window: Context window dict containing a ``boundaries`` list.

    Returns:
        The validated list of decision dicts.

    Raises:
        ValueError: If the response or window structure is invalid, any
            decision uses an unsupported label, a reason is empty, or
            boundaries are duplicated, missing, or unexpected.
    """
    if not isinstance(response_data, dict):
        raise ValueError("LLM response must be a JSON object.")

    if not isinstance(window, dict) or not isinstance(window.get("boundaries"), list):
        raise ValueError("Window must be a dict containing a 'boundaries' list.")

    expected_ids = []
    for boundary in window["boundaries"]:
        if not isinstance(boundary, dict) or not _is_non_empty_string(
            boundary.get("boundary_id")
        ):
            raise ValueError(
                f"Window contains an invalid boundary entry: {boundary!r}"
            )
        expected_ids.append(boundary["boundary_id"])

    decisions = response_data.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("Missing or invalid 'decisions' list.")

    received_ids = []

    for index, item in enumerate(decisions):
        if not isinstance(item, dict):
            raise ValueError(
                f"Decision at index {index} must be a JSON object."
            )

        boundary_id = item.get("boundary_id")
        decision = item.get("decision")
        reason = item.get("reason")

        if not _is_non_empty_string(boundary_id) or boundary_id != boundary_id.strip():
            raise ValueError(
                f"Invalid boundary_id at index {index}: {boundary_id!r}"
            )

        # Reject invalid values strictly instead of coercing them silently.
        if not isinstance(decision, str) or decision not in VALID_DECISIONS:
            raise ValueError(
                f"Invalid decision for {boundary_id}: {decision!r}"
            )

        if not _is_non_empty_string(reason):
            raise ValueError(
                f"Missing or empty reason for boundary {boundary_id}"
            )

        received_ids.append(boundary_id)

    # Reuse the shared coverage check for duplicate, missing, and extra IDs.
    validate_boundary_coverage(expected_ids, received_ids)

    return decisions


def compute_boundary_fingerprint(
    video_id,
    blocks,
    model_name,
    prompt_version="v1",
):
    """
    Compute a deterministic SHA-256 hash for a video's boundary inputs.

    Save this fingerprint alongside boundary decisions so future runs can
    tell whether block text, block identity, timestamps, model name, or
    prompt version changed since those decisions were generated.

    Args:
        video_id: Non-empty video identifier string.
        blocks: Non-empty list of candidate block dicts.
        model_name: Name of the LLM model used for boundary detection.
        prompt_version: Version tag for the prompt template.

    Returns:
        A 64-character lowercase SHA-256 hex digest string.

    Raises:
        ValueError: If any input is missing or invalid.
    """
    if not _is_non_empty_string(video_id):
        raise ValueError("video_id must be a non-empty string.")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("blocks must be a non-empty list.")
    if not _is_non_empty_string(model_name):
        raise ValueError("model_name must be a non-empty string.")
    if not _is_non_empty_string(prompt_version):
        raise ValueError("prompt_version must be a non-empty string.")

    payload = {
        "video_id": video_id,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "blocks": [
            {
                "block_id": block["block_id"],
                "start_time": block["start_time"],
                "end_time": block["end_time"],
                "text": block["text"],
            }
            for block in blocks
        ],
    }

    # sort_keys=True guarantees identical dicts always hash identically.
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()
