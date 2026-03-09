# src/dataset_loader.py
from datasets import load_dataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_swe_bench(dataset_name="princeton-nlp/SWE-bench_Lite", split="test", limit=None):
    """
    Loads issues from SWE-bench to supply the language models with tasks.
    We default to SWE-bench_Lite for lower complexity experimentation,
    but can be swapped to 'princeton-nlp/SWE-bench' or a custom SWE-bench+
    dataset path.
    """
    logger.info(f"Loading dataset: {dataset_name} ({split})")
    
    try:
        ds = load_dataset(dataset_name, split=split)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return []

    # Filter/limit if requested
    if limit and limit > 0:
        ds = ds.select(range(min(limit, len(ds))))
        
    tasks = []
    for item in ds:
        tasks.append({
            "instance_id": item.get("instance_id"),
            "repo": item.get("repo"),
            "base_commit": item.get("base_commit"),
            "problem_statement": item.get("problem_statement"),
            "hints_text": item.get("hints_text", ""),
            "patch": item.get("patch", "") # Ground truth patch
        })
        
    logger.info(f"Loaded {len(tasks)} tasks.")
    return tasks

if __name__ == "__main__":
    # Smoke test loader
    tasks = load_swe_bench(limit=2)
    for t in tasks:
        print(t["instance_id"], "-", t["repo"])
