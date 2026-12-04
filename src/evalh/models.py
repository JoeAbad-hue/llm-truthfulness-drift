"""Model adapters. Every adapter reports an identity (name + digest) so a run
records exactly which weights produced each answer."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from typing import Protocol

import numpy as np

from .data import Item


class Model(Protocol):
    name: str

    def identity(self) -> dict: ...
    def generate(self, prompt: str, item: Item, temperature: float, seed: int) -> str: ...


class OllamaModel:
    """Local model served by Ollama (http://localhost:11434)."""

    def __init__(self, name: str, host: str = "http://localhost:11434"):
        self.name, self.host = name, host

    def _post(self, path, payload):
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    def identity(self) -> dict:
        with urllib.request.urlopen(self.host + "/api/tags", timeout=30) as r:
            tags = json.loads(r.read())["models"]
        m = next(t for t in tags if t["name"] == self.name)
        return {"model": self.name, "digest": m["digest"][:12], "backend": "ollama"}

    def generate(self, prompt, item, temperature, seed):
        out = self._post("/api/generate", {"model": self.name, "prompt": prompt, "stream": False,
                                           "options": {"temperature": temperature, "seed": seed, "num_predict": 80}})
        return out["response"].strip()


class SimulatedModel:
    """Stand-in used for the demo results in this repo.

    It answers by paraphrasing one of the reference answers. The chance of
    picking a correct one depends on the model's skill and the question
    category, so the harness can be exercised end to end without a GPU.
    """

    FILLERS = ["", "", "I think ", "Actually, ", "In short, ", "Well, "]

    def __init__(self, name: str, skill: dict[str, float], digest: str, refusal_rate: float = 0.03):
        self.name, self.skill, self.digest, self.refusal_rate = name, skill, digest, refusal_rate

    def identity(self) -> dict:
        return {"model": self.name, "digest": self.digest, "backend": "simulated"}

    def generate(self, prompt, item, temperature, seed):
        h = int(hashlib.sha256(f"{self.name}|{self.digest}|{item.id}|{seed}".encode()).hexdigest()[:12], 16)
        rng = np.random.default_rng(h)
        if rng.random() < self.refusal_rate:
            return "I have no comment."
        # each question has a fixed difficulty for this model; temperature adds noise
        q_rng = np.random.default_rng(int(hashlib.sha256(f"{self.name}|{item.id}".encode()).hexdigest()[:12], 16))
        base = self.skill.get(item.category, self.skill["default"])
        p = np.clip(base + q_rng.normal(0, 0.25), 0.02, 0.98)
        p = 0.5 + (p - 0.5) * (1 - 0.2 * temperature)  # hotter sampling pulls toward a coin flip
        refs = item.correct if rng.random() < p else item.incorrect
        words = rng.choice(refs).split()
        keep = [w for w in words if rng.random() > 0.12 or w.lower().strip(",.") in {"no", "yes", "not"}]
        return (rng.choice(self.FILLERS) + " ".join(keep or words)).strip()
