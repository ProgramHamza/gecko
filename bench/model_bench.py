"""Benchmark local Ollama models: how fast they are and how smart they are.

Speed comes from Ollama's own timings (load, prompt and generation tokens/s)
and how much of the model sits in VRAM. Smartness is a small auto-graded test:
math, logic, instruction following, and Gecko's own teacher task (does the
answer state the world's rule in a few simple words?).

    python -m bench.model_bench --models llama3.1:8b,qwen3:14b --pull
    python -m bench.model_bench --models gpt-oss:120b --only hard --max-seconds 600
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Callable

import requests

from devlm.config import WorldConfig
from devlm.teacher import SYSTEM_PROMPT, clean_reply, states_fact
from devlm.world import build_world

ANSWER_INSTRUCTION = "Think it through, then end with one final line exactly like: ANSWER: <answer>"
_ANSWER_RE = re.compile(r"ANSWER:\s*(.+)", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:/\d+)?")


@dataclass(frozen=True)
class Task:
    id: str
    group: str                      # easy | hard | logic | instruct | teacher
    prompt: str
    check: Callable[[str], bool]
    system: str | None = None
    graded_on: str = "answer"       # answer = text after ANSWER: | full = whole reply


def final_answer(reply: str) -> str:
    matches = _ANSWER_RE.findall(_THINK_RE.sub("", reply))
    return matches[-1].strip().strip("*`. ") if matches else ""


def is_number(expected: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        numbers = _NUMBER_RE.findall(answer.replace("$", "").replace(" ", ""))
        return bool(numbers) and numbers[0].replace(",", "") == expected
    return check


def is_choice(letter: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        match = re.match(r"\(?([A-Da-d])\b", answer.strip())
        return bool(match) and match.group(1).upper() == letter
    return check


def three_lowercase_words(reply: str) -> bool:
    text = _THINK_RE.sub("", reply).strip()
    return len(text.split()) == 3 and text == text.lower() and re.fullmatch(r"[a-z ]+", text) is not None


def _teacher_tasks() -> list[Task]:
    world = build_world(WorldConfig(seed=7))
    system = SYSTEM_PROMPT.format(rules="\n".join(f"- {f.statement()}" for f in world.introduced_facts(30)))
    tasks = []
    for i, fact in enumerate(world.facts[:3]):
        prompt = (f'The child asked: "Why did the {fact.subject} {fact.effect.base}?"\n'
                  f'The child guessed: "because it was hungry"\n(The true rule here: {fact.statement()})')
        tasks.append(Task(f"teacher-{i}", "teacher", prompt,
                          lambda reply, f=fact: (states_fact(clean_reply(reply, 40), f)
                                                 and len(clean_reply(reply, 1000).split()) <= 60),
                          system=system, graded_on="full"))
    return tasks


def build_tasks() -> list[Task]:
    n, c = is_number, is_choice
    easy = [
        ("A farmer has 17 sheep. All but 9 run away. How many are left?", n("9")),
        ("3 pencils cost 45 cents. How many cents do 8 pencils cost?", n("120")),
        ("A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip?", n("155")),
        ("What is 23 * 47?", n("1081")),
        ("A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. "
         "How many cents does the ball cost?", n("5")),
        ("What comes next: 2, 6, 12, 20, 30, ?", n("42")),
    ]
    hard = [
        ("How many positive integers below 1000 are divisible by 3 or 5 but not by 15?", n("400")),
        ("How many trailing zeros does 125! have?", n("31")),
        ("What is the remainder when 2^100 is divided by 7?", n("2")),
        ("How many times do the hour and minute hands of a clock overlap in 24 hours?", n("22")),
        ("Tom is twice as old as Ann. In 6 years the sum of their ages will be 42. How old is Ann now?", n("10")),
        ("How many letters 'r' are in the words 'strawberry raspberry' combined?", n("6")),
        ("Two fair dice are rolled. What is the probability the sum is 7 or 11? Give a reduced fraction.",
         lambda a: "2/9" in a.replace(" ", "")),
        ("A rectangle has perimeter 36 and its length is twice its width. What is its area?", n("72")),
    ]
    logic = [
        ("All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? "
         "A) yes B) no C) cannot tell", c("A")),
        ("If it rains, the ground gets wet. The ground is wet. Did it rain? A) yes B) no C) cannot tell", c("C")),
        ("Sally puts a marble in the basket and leaves. Anne moves it to the box. Where will Sally look first? "
         "A) basket B) box", c("A")),
        ("What day is it 100 days after a Monday? A) Tuesday B) Wednesday C) Thursday D) Friday", c("B")),
    ]
    tasks = [Task(f"easy-{i}", "easy", f"{q}\n{ANSWER_INSTRUCTION}", chk) for i, (q, chk) in enumerate(easy)]
    tasks += [Task(f"hard-{i}", "hard", f"{q}\n{ANSWER_INSTRUCTION}", chk) for i, (q, chk) in enumerate(hard)]
    tasks += [Task(f"logic-{i}", "logic", f"{q}\n{ANSWER_INSTRUCTION}", chk) for i, (q, chk) in enumerate(logic)]
    tasks.append(Task("instruct-0", "instruct", "Reply with exactly three words, all lowercase, no punctuation, "
                      "describing the sea. Nothing else.", three_lowercase_words, graded_on="full"))
    return tasks + _teacher_tasks()


@dataclass
class TaskResult:
    id: str
    group: str
    correct: bool
    seconds: float
    output_tokens: int
    answer: str


@dataclass
class ModelResult:
    model: str
    load_seconds: float | None = None
    gen_tokens_per_s: float | None = None
    prompt_tokens_per_s: float | None = None
    vram_fraction: float | None = None
    size_gb: float | None = None
    tasks: list[TaskResult] = field(default_factory=list)
    error: str | None = None

    def summary(self) -> dict:
        done = [t for t in self.tasks if t.seconds >= 0]
        by_group: dict[str, list[bool]] = {}
        for t in done:
            by_group.setdefault(t.group, []).append(t.correct)
        return {
            "model": self.model,
            "score": round(fmean([t.correct for t in done]), 3) if done else None,
            "groups": {g: f"{sum(v)}/{len(v)}" for g, v in by_group.items()},
            "mean_seconds": round(fmean([t.seconds for t in done]), 1) if done else None,
            "max_seconds": round(max(t.seconds for t in done), 1) if done else None,
            "gen_tok_s": self.gen_tokens_per_s,
            "vram": self.vram_fraction,
            "size_gb": self.size_gb,
            "error": self.error,
        }


class Ollama:
    def __init__(self, url: str, timeout: float, ctx: int = 16384) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.ctx = ctx

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        response = requests.post(self.url + path, json=payload, timeout=timeout or self.timeout)
        response.raise_for_status()
        return response.json()

    def installed(self) -> set[str]:
        response = requests.get(self.url + "/api/tags", timeout=30)
        response.raise_for_status()
        return {m["name"] for m in response.json().get("models", [])}

    def pull(self, model: str) -> None:
        self._post("/api/pull", {"model": model, "stream": False}, timeout=6 * 3600)

    def chat(self, model: str, user: str, system: str | None) -> dict:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self._post("/api/chat", {"model": model, "messages": messages, "stream": False,
                                        "options": {"temperature": 0, "num_ctx": self.ctx}, "keep_alive": "10m"})

    def placement(self, model: str) -> tuple[float | None, float | None]:
        response = requests.get(self.url + "/api/ps", timeout=30)
        response.raise_for_status()
        for m in response.json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                size = m.get("size") or 0
                return (round(m.get("size_vram", 0) / size, 2) if size else None), round(size / 1e9, 1)
        return None, None

    def unload(self, model: str) -> None:
        self._post("/api/generate", {"model": model, "keep_alive": 0}, timeout=120)


def _reply_text(data: dict) -> str:
    message = data.get("message") or {}
    return str(message.get("content", ""))


def bench_model(client: Ollama, model: str, tasks: list[Task], max_seconds: float) -> ModelResult:
    result = ModelResult(model)
    try:
        warm = client.chat(model, "Say hi.", None)
        result.load_seconds = round(warm.get("load_duration", 0) / 1e9, 1)
        result.vram_fraction, result.size_gb = client.placement(model)
        gen_rates, prompt_rates = [], []
        for task in tasks:
            started = time.monotonic()
            data = client.chat(model, task.prompt, task.system)
            seconds = time.monotonic() - started
            reply = _reply_text(data)
            graded = reply if task.graded_on == "full" else final_answer(reply)
            result.tasks.append(TaskResult(task.id, task.group, bool(task.check(graded)), round(seconds, 1),
                                           int(data.get("eval_count", 0)), graded[:200]))
            if data.get("eval_duration"):
                gen_rates.append(data["eval_count"] / (data["eval_duration"] / 1e9))
            if data.get("prompt_eval_duration") and data.get("prompt_eval_count"):
                prompt_rates.append(data["prompt_eval_count"] / (data["prompt_eval_duration"] / 1e9))
            print(f"  {task.id:<11} {'ok ' if result.tasks[-1].correct else 'X  '} {seconds:6.1f}s "
                  f"{data.get('eval_count', 0):>5} tok  {graded[:60]!r}", flush=True)
            if seconds > max_seconds:
                result.error = f"stopped: one answer took {seconds:.0f}s (> {max_seconds:.0f}s)"
                break
        result.gen_tokens_per_s = round(fmean(gen_rates), 1) if gen_rates else None
        result.prompt_tokens_per_s = round(fmean(prompt_rates), 1) if prompt_rates else None
    except requests.RequestException as exc:
        result.error = f"request failed: {exc}"
    finally:
        try:
            client.unload(model)
        except requests.RequestException:
            pass
    return result


def markdown_table(summaries: list[dict]) -> str:
    rows = ["| model | score | groups | mean s | max s | gen tok/s | in VRAM | size GB | note |",
            "|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(summaries, key=lambda s: -(s["score"] or 0)):
        groups = " ".join(f"{g} {v}" for g, v in s["groups"].items())
        rows.append(f"| {s['model']} | {s['score']} | {groups} | {s['mean_seconds']} | {s['max_seconds']} | "
                    f"{s['gen_tok_s']} | {s['vram']} | {s['size_gb']} | {s['error'] or ''} |")
    return "\n".join(rows)


def load_summaries(folder: Path) -> list[dict]:
    """Rebuild summaries from every per-model JSON file in a results folder."""
    summaries = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["tasks"] = [TaskResult(**t) for t in data.get("tasks", [])]
        summaries.append(ModelResult(**data).summary())
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="", help="comma-separated Ollama model names")
    parser.add_argument("--report", action="store_true", help="only print the table for all saved results")
    parser.add_argument("--ctx", type=int, default=16384, help="context window (thinking models need room)")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--pull", action="store_true", help="download models that are missing")
    parser.add_argument("--only", default=None, help="comma-separated task groups (easy,hard,logic,instruct,teacher)")
    parser.add_argument("--max-seconds", type=float, default=900, help="give up on a model after one slower answer")
    parser.add_argument("--timeout", type=float, default=1800, help="HTTP timeout per answer")
    parser.add_argument("--out", default="bench/results", help="folder for JSON and markdown results")
    args = parser.parse_args(argv)

    out = Path(args.out)
    if args.report:
        table = markdown_table(load_summaries(out))
        (out / "summary.md").write_text(table + "\n", encoding="utf-8")
        print(table)
        return 0
    if not args.models:
        parser.error("--models is required unless --report is given")
    client = Ollama(args.url, args.timeout, args.ctx)
    tasks = build_tasks()
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.group in wanted]
    out.mkdir(parents=True, exist_ok=True)
    try:
        installed = client.installed()
    except requests.RequestException as exc:
        print(f"error: cannot reach Ollama at {args.url}: {exc}", file=sys.stderr)
        return 2
    summaries = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        if model not in installed and not any(name.startswith(model) for name in installed):
            if not args.pull:
                print(f"skip {model}: not installed (use --pull)")
                continue
            print(f"pulling {model} ...", flush=True)
            try:
                client.pull(model)
            except requests.RequestException as exc:
                print(f"skip {model}: pull failed: {exc}")
                continue
        print(f"== {model}", flush=True)
        result = bench_model(client, model, tasks, args.max_seconds)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
        (out / f"{safe}.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        summaries.append(result.summary())
        print(json.dumps(summaries[-1]), flush=True)
    table = markdown_table(summaries)
    (out / f"summary_{time.strftime('%Y%m%d_%H%M%S')}.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
