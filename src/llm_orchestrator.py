# src/llm_orchestrator.py
"""
Real LLM inference orchestrator using vLLM.
Generates actual patches for SWE-bench tasks.
"""

import logging
import time
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PATCH_PROMPT_TEMPLATE = """You are an expert software engineer. You are given a GitHub issue description from a Python repository. Your task is to generate a patch that fixes the issue.

## Issue Description
{problem_statement}

## Instructions
- Output ONLY a unified diff patch that can be applied with `git apply`.
- The patch should fix the described issue.
- Do not include explanations, only the patch.
- Format:
```diff
--- a/path/to/file.py
+++ b/path/to/file.py
@@ -line,count +line,count @@
 context
-old line
+new line
 context
```

## Patch
"""

CRITIQUE_PROMPT_TEMPLATE = """You are an expert code reviewer. A patch was generated to fix the following issue, but it may contain errors.

## Issue Description
{problem_statement}

## Generated Patch
{patch}

## Test Failures
{failures}

## Instructions
Generate an improved patch that fixes the issue. Output ONLY a unified diff patch.

## Improved Patch
"""


class LLMOrchestrator:
    """Orchestrator that dispatches SWE-bench tasks to vLLM models."""

    def __init__(self, model_id, use_vllm=True, gpu_memory_utilization=0.90,
                 max_model_len=4096):
        self.model_id = model_id
        self.use_vllm = use_vllm
        self._llm = None
        self._sampling_params = None
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        logger.info(f"Orchestrator configured for model: {model_id}")

    def _init_model(self):
        """Lazy-load the vLLM model on first use."""
        if self._llm is not None:
            return

        if self.use_vllm:
            from vllm import LLM, SamplingParams
            logger.info(f"Loading model {self.model_id} via vLLM...")
            self._llm = LLM(
                model=self.model_id,
                trust_remote_code=True,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                dtype="float16"
            )
            self._sampling_params = SamplingParams(
                temperature=0.2,
                top_p=0.95,
                max_tokens=2048,
                stop=["```\n\n", "\n\n## "]
            )
            logger.info("Model loaded successfully.")
        else:
            logger.info("Running in dummy mode (no real inference).")

    def _generate(self, prompt, temperature=0.2):
        """Generate text from the model."""
        self._init_model()

        if not self.use_vllm:
            return f"--- dummy patch ---"

        from vllm import SamplingParams
        params = SamplingParams(
            temperature=temperature,
            top_p=0.95,
            max_tokens=2048,
            stop=["```\n\n", "\n\n## "]
        )

        start = time.time()
        outputs = self._llm.generate([prompt], params)
        elapsed = time.time() - start
        logger.info(f"Generation took {elapsed:.2f}s")

        return outputs[0].outputs[0].text.strip()

    def generate_patch_c1(self, task):
        """Condition 1: Single model, zero-shot."""
        prompt = PATCH_PROMPT_TEMPLATE.format(
            problem_statement=task["problem_statement"][:3000]
        )
        return self._generate(prompt)

    def generate_patch_c2(self, task, max_iterations=3):
        """Condition 2: Single model with self-critique loop."""
        prompt = PATCH_PROMPT_TEMPLATE.format(
            problem_statement=task["problem_statement"][:3000]
        )
        patch = self._generate(prompt)

        for iteration in range(1, max_iterations):
            critique_prompt = CRITIQUE_PROMPT_TEMPLATE.format(
                problem_statement=task["problem_statement"][:2000],
                patch=patch[:1500],
                failures=f"Iteration {iteration}: The previous patch may have issues. Please review and improve it."
            )
            improved = self._generate(critique_prompt)
            if improved and len(improved) > 10:
                patch = improved
            else:
                break

        return patch

    def generate_patch_c3(self, task, num_samples=4):
        """Condition 3: Parallel ensemble with different temperatures."""
        temperatures = [0.1, 0.3, 0.6, 0.9][:num_samples]
        prompt = PATCH_PROMPT_TEMPLATE.format(
            problem_statement=task["problem_statement"][:3000]
        )
        patches = []
        for t in temperatures:
            p = self._generate(prompt, temperature=t)
            patches.append(p)
        # Return the longest non-empty patch as a simple heuristic
        patches = [p for p in patches if p and len(p) > 10]
        if patches:
            return max(patches, key=len)
        return patches[0] if patches else "--- no valid patch ---"

    def run_condition(self, condition, task):
        """Dispatch to the appropriate condition handler."""
        if condition == "C1":
            return self.generate_patch_c1(task)
        elif condition == "C2":
            return self.generate_patch_c2(task)
        elif condition == "C3":
            return self.generate_patch_c3(task)
        else:
            raise ValueError(f"Unknown condition: {condition}")
