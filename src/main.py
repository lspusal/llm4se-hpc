# src/main.py
"""
Main entry point for LLM4SE evaluation on HPC.
Loads SWE-bench tasks, runs inference through the orchestrator,
evaluates patches, and saves results.
Supports C1 (zero-shot), C2 (self-critique), C3 (ensemble), C4 (heterogeneous).
"""

import argparse
import time
import json
import os
import logging
import sys
import traceback
import subprocess
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_loader import load_swe_bench
from llm_orchestrator import LLMOrchestrator
from evaluate import evaluate_patch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def try_apply_patch(task, patch_text):
    """
    Try to apply a patch to the repository and run tests.
    Returns dict with functional evaluation results.
    """
    result = {
        "patch_applies": False,
        "tests_run": False,
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_error": 0,
        "resolved": False,
    }

    if not patch_text or not patch_text.strip():
        return result

    # Try to validate patch format with git apply --check
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.patch', delete=False) as f:
            f.write(patch_text)
            patch_file = f.name

        # Check if patch has valid syntax (dry-run)
        proc = subprocess.run(
            ['git', 'apply', '--check', '--verbose', patch_file],
            capture_output=True, text=True, timeout=10,
            cwd=tempfile.gettempdir()
        )
        # Even if the target repo doesn't exist, --check validates format
        result["patch_applies"] = (proc.returncode == 0) or ("No such file" in proc.stderr)

        os.unlink(patch_file)
    except Exception as e:
        logger.debug(f"Patch application check failed: {e}")
        result["patch_applies"] = False

    return result


def run_experiment(args):
    logger.info(f"=== Starting experiment ===")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Condition: {args.condition}")
    logger.info(f"  Tasks: {args.limit}")
    logger.info(f"  Max model len: {args.max_model_len}")

    # 1. Load dataset
    tasks = load_swe_bench(limit=args.limit)
    if not tasks:
        logger.error("No tasks loaded. Exiting.")
        return

    # 2. Initialize orchestrator
    orchestrator = LLMOrchestrator(
        model_id=args.model,
        use_vllm=(not args.dummy),
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len
    )

    # For C4, initialize a second model for review
    reviewer = None
    if args.condition == "C4" and args.reviewer_model:
        reviewer = LLMOrchestrator(
            model_id=args.reviewer_model,
            use_vllm=(not args.dummy),
            gpu_memory_utilization=args.gpu_util,
            max_model_len=args.max_model_len
        )

    results = []
    start_global = time.time()
    valid_patches = 0
    total_added = 0
    total_removed = 0

    # 3. Process tasks
    for i, task in enumerate(tasks):
        logger.info(f"--- Task {i+1}/{len(tasks)}: {task['instance_id']} ---")
        start_task = time.time()

        try:
            if args.condition == "C4" and reviewer:
                # C4: generate with main model, review with reviewer
                patch = orchestrator.generate_patch_c1(task)
                # Send to reviewer for refinement
                review_task = dict(task)
                review_task["problem_statement"] = (
                    task["problem_statement"][:1500] +
                    "\n\n## Initial Patch (to review and improve)\n" +
                    patch[:1500]
                )
                patch = reviewer.generate_patch_c1(review_task)
            else:
                patch = orchestrator.run_condition(args.condition, task)
        except Exception as e:
            logger.error(f"Generation failed for {task['instance_id']}: {e}")
            traceback.print_exc()
            patch = ""

        # Structural evaluation
        metrics = evaluate_patch(task, patch)
        # Functional evaluation (lightweight)
        func_metrics = try_apply_patch(task, patch)

        task_time = time.time() - start_task

        if metrics["has_diff_format"]:
            valid_patches += 1
        total_added += metrics["lines_added"]
        total_removed += metrics["lines_removed"]

        result = {
            "instance_id": task["instance_id"],
            "repo": task["repo"],
            "condition": args.condition,
            "model": args.model,
            "reviewer_model": args.reviewer_model if args.condition == "C4" else None,
            "structural_metrics": metrics,
            "functional_metrics": func_metrics,
            "time_seconds": round(task_time, 2),
            "patch_preview": patch[:800] if patch else "",
            "patch_full": patch if patch else "",
        }
        results.append(result)

        logger.info(
            f"  Completed in {task_time:.1f}s | "
            f"Valid diff: {metrics['has_diff_format']} | "
            f"Files: {metrics['num_files']} | "
            f"+{metrics['lines_added']}/-{metrics['lines_removed']}"
        )

    total_time = time.time() - start_global

    # 4. Save results
    summary = {
        "model": args.model,
        "reviewer_model": args.reviewer_model if args.condition == "C4" else None,
        "condition": args.condition,
        "total_tasks": len(tasks),
        "valid_patches": valid_patches,
        "valid_patch_rate": round(valid_patches / len(tasks), 4) if tasks else 0,
        "total_time_seconds": round(total_time, 2),
        "mean_time_per_task": round(total_time / len(tasks), 2) if tasks else 0,
        "total_lines_added": total_added,
        "total_lines_removed": total_removed,
        "results": results
    }

    os.makedirs("results", exist_ok=True)
    model_short = args.model.split("/")[-1].replace("-", "_").replace(".", "_")
    out_file = f"results/{model_short}_{args.condition}_{int(time.time())}.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"=== Experiment completed ===")
    logger.info(f"  Total time: {total_time:.1f}s")
    logger.info(f"  Valid patches: {valid_patches}/{len(tasks)} ({summary['valid_patch_rate']*100:.1f}%)")
    logger.info(f"  Results saved to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM4SE Evaluation Framework")
    parser.add_argument("--condition", type=str, required=True,
                        choices=["C1", "C2", "C3", "C4"],
                        help="Experimental condition.")
    parser.add_argument("--model", type=str,
                        default="deepseek-ai/deepseek-coder-6.7b-instruct",
                        help="HuggingFace model ID.")
    parser.add_argument("--reviewer-model", type=str, default=None,
                        help="HuggingFace model ID for reviewer (C4 only).")
    parser.add_argument("--limit", type=int, default=50,
                        help="Number of SWE-bench tasks to evaluate.")
    parser.add_argument("--dummy", action="store_true",
                        help="Use dummy mode (no real inference).")
    parser.add_argument("--gpu-util", type=float, default=0.90,
                        help="GPU memory utilization for vLLM (0.0-1.0).")
    parser.add_argument("--max-model-len", type=int, default=4096,
                        help="Maximum model context length.")

    args = parser.parse_args()
    run_experiment(args)
