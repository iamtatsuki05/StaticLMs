"""Few-shot examples of `lambada_openai_devshots`: the passages of the original LAMBADA development set."""

from typing import Any

from datasets import load_dataset


def development_passages() -> list[dict[str, Any]]:
    return [{'text': row['text']} for row in load_dataset('cimec/lambada', split='validation')]
