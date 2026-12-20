"""The teacher: a bigger model (or a script) that answers the child's questions.

The teacher knows the world's true rules. Every answer from an LLM teacher is
checked against those rules, and the scripted answer is used instead (and the
fallback logged) when the reply
* is empty, or is not text,
* for an event with a rule: does not state the subject, the whole effect and the condition phrase
  as whole words, negates the rule, or mentions another creature,
* for an event without a rule: does not say there is no rule / it just happens / sometimes,
  or invents a rule (another creature, another effect, a condition the question did not mention).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import requests

from devlm.config import TeacherConfig
from devlm.world import CONDITIONS, EFFECTS, STILL, Effect, Fact, World

log = logging.getLogger(__name__)

OLLAMA_TEMPERATURE = 0.7

SYSTEM_PROMPT = """You are a warm, patient caregiver talking to a very young child who is learning \
about a small meadow. The meadow has invented creatures. These are the TRUE rules of the meadow:
{rules}

How to answer:
- Use 1 to 3 very short sentences with small, simple words, like a picture book.
- Always say the true rule plainly: use the creature's name and say when it happens, \
like "When it is rainy, the zibo hums."
- If the child's guess was wrong, gently say so.
- If something has no rule, say there is no rule and it just happens sometimes. Do not mention \
any other creature or rule then.
- Never invent rules that are not in the list. Do not use lists, markdown, or emojis."""

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_ORPHAN_RE = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_NEGATION_RE = re.compile(r"\b(?:not|never|cannot)\b|n't\b")
_NO_RULE_RE = re.compile(r"\bno rule\b|\bno reason\b|\bjust happen(?:s|ed)?\b|\bsometimes\b")
_NIGHT_PHRASES = ("at night", "when it is night", "during the night", "in the night")


class TeacherError(RuntimeError):
    """The teacher backend failed (network, API error, refusal)."""


@dataclass(frozen=True)
class Answer:
    text: str
    source: str                # scripted | ollama | anthropic | fallback


@dataclass(frozen=True)
class Question:
    question: str
    child_attempt: str
    subject: str
    fact: Fact | None


class Teacher(Protocol):
    def check(self) -> None: ...
    def explain(self, q: Question, world: World, day: int) -> Answer: ...
    def lesson(self, fact: Fact, world: World, day: int) -> Answer: ...


def scripted_explanation(q: Question) -> str:
    if q.fact is None:
        return f"Good question! Sometimes the {q.subject} just does that. There is no rule for it."
    return f"Good question! {q.fact.statement()}"


def scripted_lesson(fact: Fact) -> str:
    return f"Let me tell you about the {fact.subject}. {fact.statement()}"


class ScriptedTeacher:
    """Rule-based teacher: free, offline, always correct. Also the safety net for LLM teachers."""

    def check(self) -> None:
        return None

    def explain(self, q: Question, world: World, day: int) -> Answer:
        return Answer(scripted_explanation(q), "scripted")

    def lesson(self, fact: Fact, world: World, day: int) -> Answer:
        return Answer(scripted_lesson(fact), "scripted")


def clean_reply(text: str, max_words: int) -> str:
    text = _THINK_RE.sub("", text)
    text = _THINK_UNCLOSED_RE.sub("", text)               # a thinking block that never closed
    text = _THINK_ORPHAN_RE.sub("", text)                 # a closing tag whose opening tag was dropped
    text = text.replace("*", "").strip()
    text = " ".join(text.split())
    words = text.split(" ")
    if len(words) <= max_words:
        return text
    clipped = " ".join(words[:max_words])
    end = max(clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
    return clipped[:end + 1] if end > 0 else clipped


def _normalise(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("it's", "it is").replace("whenever", "when")
    return " ".join(text.split())


def _has_phrase(text: str, phrase: str) -> bool:
    """Whole-word match of a (multi-word) phrase: 'hum' is not found in 'human'."""
    pattern = r"(?<![a-z])" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"(?![a-z])"
    return re.search(pattern, text) is not None


def _effect_forms(effect: Effect) -> tuple[str, ...]:
    return effect.base, effect.present, effect.past


def _mentions_effect(text: str, effect: Effect) -> bool:
    return any(_has_phrase(text, form) for form in _effect_forms(effect))


def _condition_phrases(fact: Fact) -> tuple[str, ...]:
    when = fact.condition.when
    return (when, *_NIGHT_PHRASES) if fact.condition_key == "night" else (when,)


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text) if s]


def states_fact(text: str, fact: Fact, others: Sequence[str] = ()) -> bool:
    """True only if the reply states this rule completely and does not contradict or pad it.

    The subject and the whole effect phrase must appear as whole words in one sentence that is not negated,
    the condition phrase must appear, and no other creature (`others`) may be mentioned."""
    norm = _normalise(text)
    if any(_has_phrase(norm, other) for other in others):
        return False
    if not any(_has_phrase(norm, phrase) for phrase in _condition_phrases(fact)):
        return False
    stating = [s for s in _sentences(norm) if _has_phrase(s, fact.subject) and _mentions_effect(s, fact.effect)]
    if not stating:
        return False
    effect_sentences = [s for s in _sentences(norm) if _mentions_effect(s, fact.effect)]
    return not any(_NEGATION_RE.search(s) for s in effect_sentences)


def states_no_rule(text: str, question: Question, others: Sequence[str] = ()) -> bool:
    """For an event without a rule: the reply must say so, and must not invent a rule.

    Another creature, an effect or a condition that the question itself did not mention counts as invented."""
    norm = _normalise(text)
    asked = _normalise(question.question)
    if not _NO_RULE_RE.search(norm) or any(_has_phrase(norm, other) for other in others):
        return False
    for effect in EFFECTS + (STILL,):
        if _mentions_effect(norm, effect) and not _mentions_effect(asked, effect):
            return False
    conditions = [p for c in CONDITIONS for p in ((c.when, *_NIGHT_PHRASES) if c.key == "night" else (c.when,))]
    return not any(_has_phrase(norm, p) and not _has_phrase(asked, p) for p in conditions)


def _other_names(world: World, subject: str) -> tuple[str, ...]:
    names = [c.name for c in world.creatures + world.control_creatures]
    return tuple(n for n in names if n != subject)


class LLMTeacher:
    """Shared prompting + validation; subclasses implement _complete()."""

    source = "llm"

    def __init__(self, cfg: TeacherConfig) -> None:
        self.cfg = cfg
        self.fallbacks = 0

    def _complete(self, system: str, user: str) -> str:
        raise NotImplementedError

    def check(self) -> None:
        self._complete("Reply with the single word: ready", "Are you ready?")

    def _system(self, world: World, day: int) -> str:
        rules = "\n".join(f"- {f.statement()}" for f in world.introduced_facts(day))
        return SYSTEM_PROMPT.format(rules=rules or "- (no creatures yet)")

    def _ask(self, system: str, user: str, accept: Callable[[str], bool], fallback: str) -> Answer:
        try:
            raw = self._complete(system, user)
        except TeacherError as exc:
            log.warning("Teacher failed, using scripted answer: %s", exc)
            self.fallbacks += 1
            return Answer(fallback, "fallback")
        text = clean_reply(raw, self.cfg.max_words) if isinstance(raw, str) else ""
        if not text or not accept(text):
            log.warning("Teacher answer was not valid for this event, using scripted answer: %r", text)
            self.fallbacks += 1
            return Answer(fallback, "fallback")
        return Answer(text, self.source)

    def explain(self, q: Question, world: World, day: int) -> Answer:
        hint = (f"(The true rule here: {q.fact.statement()})" if q.fact
                else "(There is no rule for this event; it just happened.)")
        user = f'The child asked: "{q.question}"\nThe child guessed: "{q.child_attempt or "..."}"\n{hint}'
        others = _other_names(world, q.subject)
        accept = ((lambda t: states_fact(t, q.fact, others)) if q.fact
                  else (lambda t: states_no_rule(t, q, others)))
        return self._ask(self._system(world, day), user, accept, scripted_explanation(q))

    def lesson(self, fact: Fact, world: World, day: int) -> Answer:
        user = f"Tell the child a tiny story (2 or 3 sentences) that teaches this rule: {fact.statement()}"
        others = _other_names(world, fact.subject)
        return self._ask(self._system(world, day), user, lambda t: states_fact(t, fact, others),
                         scripted_lesson(fact))


class OllamaTeacher(LLMTeacher):
    """Local model served by Ollama (https://ollama.com). Free, runs on your GPU."""

    source = "ollama"

    def _complete(self, system: str, user: str) -> str:
        url = self.cfg.ollama_url.rstrip("/") + "/api/chat"
        payload = {
            "model": self.cfg.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "think": self.cfg.think,
            "options": {"temperature": OLLAMA_TEMPERATURE, "seed": self.cfg.seed},
        }
        try:
            response = requests.post(url, json=payload, timeout=self.cfg.timeout_seconds)
            response.raise_for_status()
            return str(response.json()["message"]["content"])
        except requests.ConnectionError as exc:
            raise TeacherError(f"Cannot reach Ollama at {self.cfg.ollama_url}. Is `ollama serve` running?") from exc
        except requests.HTTPError as exc:
            body = exc.response.text[:200] if exc.response is not None else ""
            raise TeacherError(f"Ollama returned an error ({exc}). Did you `ollama pull {self.cfg.model}`? {body}") from exc
        except requests.RequestException as exc:
            raise TeacherError(f"Ollama request failed: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise TeacherError(f"Unexpected Ollama response: {exc}") from exc


class AnthropicTeacher(LLMTeacher):
    """Claude via the Anthropic API. Needs ANTHROPIC_API_KEY (or `ant auth login`)."""

    source = "anthropic"

    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__(cfg)
        try:
            import anthropic
        except ImportError as exc:
            raise TeacherError("The anthropic package is not installed: pip install -r requirements-claude.txt") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(timeout=cfg.timeout_seconds)

    def _complete(self, system: str, user: str) -> str:
        anthropic = self._anthropic
        try:
            response = self._client.beta.messages.create(
                model=self.cfg.anthropic_model,
                max_tokens=2048,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.cfg.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise TeacherError("Anthropic API key is missing or invalid (set ANTHROPIC_API_KEY in .env)") from exc
        except anthropic.RateLimitError as exc:
            raise TeacherError("Anthropic rate limit hit; try again later") from exc
        except anthropic.APIStatusError as exc:
            raise TeacherError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise TeacherError("Cannot reach the Anthropic API (network problem)") from exc
        except TypeError as exc:
            raise TeacherError(f"The installed anthropic SDK is too old ({exc}); run: "
                               "pip install --upgrade -r requirements-claude.txt") from exc
        if response.stop_reason == "refusal":
            raise TeacherError("Claude declined to answer this request")
        return "".join(block.text for block in response.content if block.type == "text")


def make_teacher(cfg: TeacherConfig) -> Teacher:
    if cfg.backend == "scripted":
        return ScriptedTeacher()
    if cfg.backend == "ollama":
        return OllamaTeacher(cfg)
    if cfg.backend == "anthropic":
        return AnthropicTeacher(cfg)
    raise ValueError(f"Unknown teacher backend: {cfg.backend}")


def pick_lesson_facts(world: World, day: int, taught: Sequence[str], count: int, rng) -> list[Fact]:
    """Prefer facts the teacher has never explained yet."""
    available = list(world.introduced_facts(day))
    fresh = [f for f in available if f.id not in set(taught)]
    pool = fresh or available
    return rng.sample(pool, min(count, len(pool)))
