# src/evaluate.py
"""
Evaluation module for generated patches.
Measures structural quality of generated patches since full Docker-based
test execution requires per-repository container setup.
"""

import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_patch(task, generated_patch):
    """
    Evaluate a generated patch for structural quality.
    
    In a full setup, this would apply the patch inside a Docker container
    and run the project's test suite. Here we measure:
    - Whether the patch looks like a valid unified diff
    - Number of files modified
    - Number of hunks
    - Lines added/removed
    """
    metrics = {
        "has_diff_format": False,
        "num_files": 0,
        "num_hunks": 0,
        "lines_added": 0,
        "lines_removed": 0,
        "patch_length": len(generated_patch),
        "is_nonempty": len(generated_patch.strip()) > 0,
    }

    if not generated_patch or not generated_patch.strip():
        return metrics

    lines = generated_patch.split("\n")

    # Check for diff format markers
    has_minus = any(l.startswith("---") for l in lines)
    has_plus = any(l.startswith("+++") for l in lines)
    has_hunk = any(l.startswith("@@") for l in lines)
    metrics["has_diff_format"] = has_minus and has_plus and has_hunk

    # Count files
    metrics["num_files"] = sum(1 for l in lines if l.startswith("--- a/") or l.startswith("--- "))
    metrics["num_hunks"] = sum(1 for l in lines if l.startswith("@@"))

    # Count added/removed lines
    for line in lines:
        if line.startswith("+") and not line.startswith("+++"):
            metrics["lines_added"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            metrics["lines_removed"] += 1

    return metrics
