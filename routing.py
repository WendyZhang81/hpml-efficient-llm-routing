"""Model-independent routers and one-model-per-request pipeline."""
from dataclasses import dataclass, field
import math
import random
import re
from time import perf_counter
from typing import Protocol


@dataclass(frozen=True)
class RouteDecision:
    selected_model: str
    router_latency_ms: float
    score: float
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.selected_model not in {"small", "large"}:
            raise ValueError("selected_model must be small or large")


class Router(Protocol):
    def route(self, prompt: str) -> RouteDecision: ...


class RandomRouter:
    def __init__(self, small_probability=0.5, seed=42):
        if not math.isfinite(small_probability) or not 0 <= small_probability <= 1:
            raise ValueError("small_probability must be finite and in [0, 1]")
        self.small_probability = small_probability
        self.rng = random.Random(seed)
        self.seed = seed

    def route(self, prompt):
        start = perf_counter()
        draw = self.rng.random()
        selected = "small" if draw < self.small_probability else "large"
        metadata = {"small_probability": self.small_probability, "seed": self.seed,
                    "random_draw": draw}
        return RouteDecision(selected, (perf_counter() - start) * 1000,
                             self.small_probability, metadata)


def word_count(prompt):
    """Whitespace-delimited words in format_question output, not chat-template tokens."""
    return len(prompt.split())


class PromptLengthRouter:
    def __init__(self, threshold, length_fn=word_count, length_unit="words"):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        self.threshold = threshold
        self.length_fn = length_fn
        self.length_unit = length_unit

    def route(self, prompt):
        start = perf_counter()
        length = self.length_fn(prompt)
        if not math.isfinite(length) or length < 0:
            raise ValueError("length_fn must return a finite nonnegative length")
        selected = "small" if length <= self.threshold else "large"
        metadata = {"prompt_length": length, "threshold": self.threshold,
                    "length_unit": self.length_unit}
        return RouteDecision(selected, (perf_counter() - start) * 1000, length, metadata)


def parse_answer(raw_output):
    """Conservative parser: accept a single A-D, optionally with a final period.

    Ambiguous or explanatory outputs remain invalid (None); raw output is retained.
    """
    match = re.fullmatch(r"([A-D])\.?", raw_output.strip())
    return match.group(1) if match else None


class RoutedPipeline:
    def __init__(self, router, generators, format_prompt, parser=parse_answer,
                 synchronize=None):
        if set(generators) != {"small", "large"}:
            raise ValueError("provide small and large generator callables")
        self.router = router
        self.generators = generators
        self.format_prompt = format_prompt
        self.parser = parser
        self.synchronize = synchronize or (lambda selected: None)

    def run(self, item):
        start = perf_counter()
        prompt = self.format_prompt(item)
        decision = self.router.route(prompt)  # Exactly one routing call.
        selected = decision.selected_model
        generation_start = perf_counter()
        self.synchronize(selected)
        response = self.generators[selected](item)  # Exactly one LLM call.
        self.synchronize(selected)
        generation_ms = (perf_counter() - generation_start) * 1000
        parsing_start = perf_counter()
        parsed = self.parser(response["raw_answer"])
        parsing_ms = (perf_counter() - parsing_start) * 1000
        elapsed_ms = (perf_counter() - start) * 1000
        reference = item.get("correct_answer")
        return {
            "question_id": item["id"], "prompt": prompt,
            "selected_model": selected, "router_score": decision.score,
            "router_metadata": decision.metadata,
            "router_latency_ms": decision.router_latency_ms,
            "generation_latency_ms": generation_ms,
            "parsing_latency_ms": parsing_ms,
            "end_to_end_latency_ms": elapsed_ms,
            "raw_output": response["raw_answer"], "parsed_answer": parsed,
            "reference_answer": reference,
            "correct": parsed == reference if reference is not None else None,
            "input_tokens": response.get("input_tokens"),
            "output_tokens": response.get("output_tokens"),
        }
