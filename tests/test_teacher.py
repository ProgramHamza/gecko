import random
import sys
import types

import pytest
import requests

from devlm.config import TeacherConfig, WorldConfig
from devlm.teacher import (LLMTeacher, OllamaTeacher, Question, ScriptedTeacher, TeacherError, clean_reply,
                           make_teacher, pick_lesson_facts, states_fact)
from devlm.world import Fact, build_world

WORLD = build_world(WorldConfig(seed=11))
FACT = WORLD.facts[0]
QUESTION = Question(f"Why did the {FACT.subject} {FACT.effect.base}?", "it was sad", FACT.subject, FACT)


class StubTeacher(LLMTeacher):
    source = "stub"

    def __init__(self, reply=None, error=None):
        super().__init__(TeacherConfig(backend="ollama"))
        self.reply, self.error, self.calls = reply, error, []

    def _complete(self, system, user):
        self.calls.append((system, user))
        if self.error:
            raise self.error
        return self.reply


def test_scripted_teacher_states_the_rule():
    answer = ScriptedTeacher().explain(QUESTION, WORLD, 1)
    assert FACT.statement() in answer.text and answer.source == "scripted"
    noise = Question("Why did the x jump?", "", "x", None)
    assert "no rule" in ScriptedTeacher().explain(noise, WORLD, 1).text
    assert FACT.statement() in ScriptedTeacher().lesson(FACT, WORLD, 1).text


def test_clean_reply_strips_thinking_markdown_and_length():
    assert clean_reply("<think>hmm</think> **Hi** there.", 10) == "Hi there."
    long = "One two three. Four five six seven eight nine ten."
    assert clean_reply(long, 5) == "One two three."


def test_states_fact_checks_subject_and_effect():
    assert states_fact(f"The {FACT.subject} {FACT.effect.present} {FACT.condition.when}.", FACT)
    assert not states_fact("Creatures do things.", FACT)


def test_llm_answer_is_used_when_it_states_the_rule():
    teacher = StubTeacher(reply=f"Yes! {FACT.statement()}")
    answer = teacher.explain(QUESTION, WORLD, 1)
    assert answer.source == "stub" and teacher.fallbacks == 0
    system, user = teacher.calls[0]
    assert FACT.statement() in system and "it was sad" in user


def test_wrong_llm_answer_falls_back_to_script():
    answer = StubTeacher(reply="Because the moon is cheese.").explain(QUESTION, WORLD, 1)
    assert answer.source == "fallback" and FACT.statement() in answer.text


def test_backend_error_falls_back_to_script():
    teacher = StubTeacher(error=TeacherError("down"))
    assert teacher.lesson(FACT, WORLD, 1).source == "fallback"
    assert teacher.fallbacks == 1


def test_only_introduced_rules_reach_the_prompt():
    late = WORLD.facts[-1]
    teacher = StubTeacher(reply=FACT.statement())
    teacher.explain(QUESTION, WORLD, 1)
    assert late.statement() not in teacher.calls[0][0]


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.text = payload, status, "body"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("404", response=self)

    def json(self):
        return self.payload


def test_ollama_request_and_response(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen.update(url=url, json=json, timeout=timeout)
        return FakeResponse({"message": {"content": FACT.statement()}})

    monkeypatch.setattr(requests, "post", fake_post)
    teacher = OllamaTeacher(TeacherConfig(model="tiny", ollama_url="http://host:1/", timeout_seconds=9))
    assert teacher.explain(QUESTION, WORLD, 1).source == "ollama"
    assert seen["url"] == "http://host:1/api/chat"
    assert seen["json"]["model"] == "tiny" and seen["json"]["stream"] is False
    assert seen["timeout"] == 9


def test_ollama_errors_become_teacher_errors(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", refuse)
    with pytest.raises(TeacherError, match="ollama serve"):
        OllamaTeacher(TeacherConfig()).check()
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse({}, status=404))
    with pytest.raises(TeacherError, match="ollama pull"):
        OllamaTeacher(TeacherConfig()).check()
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse({"oops": 1}))
    with pytest.raises(TeacherError, match="Unexpected"):
        OllamaTeacher(TeacherConfig()).check()


def test_make_teacher():
    assert isinstance(make_teacher(TeacherConfig(backend="scripted")), ScriptedTeacher)
    assert isinstance(make_teacher(TeacherConfig(backend="ollama")), OllamaTeacher)


def test_lessons_prefer_untaught_facts():
    import random
    taught = [f.id for f in WORLD.introduced_facts(1)][:-1]
    picked = pick_lesson_facts(WORLD, 1, taught, 1, random.Random(0))
    assert picked == [WORLD.introduced_facts(1)[-1]]


def test_ollama_think_setting_is_sent_and_defaults_to_off(monkeypatch):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json)
        return FakeResponse({"message": {"content": FACT.statement()}})

    monkeypatch.setattr(requests, "post", fake_post)
    OllamaTeacher(TeacherConfig(model="tiny")).explain(QUESTION, WORLD, 1)
    OllamaTeacher(TeacherConfig(model="tiny", think=True)).explain(QUESTION, WORLD, 1)
    assert [p["think"] for p in sent] == [False, True]


# ---- validation of teacher replies (F5, G2) -------------------------------------------

ZIB_RAINY = Fact("zib-rainy", "zib", "rainy", "hum", 1)
ZIB_BLUE = Fact("zib-night", "zib", "night", "turn blue", 1)
OTHERS = ("tase", "mena")


@pytest.mark.parametrize("reply", [
    "When it is rainy, the zib hums.",
    "Good job! The zib hums when it is rainy.",
    "No, the zib does not sing. The zib hums whenever it is rainy.",
    "Yes! The zib hummed when it's rainy.",
])
def test_states_fact_accepts_complete_true_statements(reply):
    assert states_fact(reply, ZIB_RAINY, OTHERS)


@pytest.mark.parametrize("reply", [
    "The zib is human and calm.",                                  # "hum" inside another word
    "The zib hums.",                                               # condition missing
    "The zib hums at night.",                                      # wrong condition
    "The zib does not hum when it is rainy.",                      # negation of the rule
    "The zib never hums when it is rainy.",
    "The zib doesn't hum when it is rainy.",
    "When it is rainy, the zib hums. The tase glows at night.",    # another creature's rule
    "When it is rainy, the tase hums.",                            # wrong creature
    "When it is rainy, it hums.",                                  # no subject
    "",
])
def test_states_fact_rejects_substrings_negations_wrong_conditions_and_other_creatures(reply):
    assert not states_fact(reply, ZIB_RAINY, OTHERS)


def test_states_fact_needs_the_whole_multi_word_effect():
    assert states_fact("The zib turns blue at night.", ZIB_BLUE)
    assert states_fact("At night the zib turned blue.", ZIB_BLUE)
    assert not states_fact("The zib turns around at night.", ZIB_BLUE)
    assert not states_fact("At night the zib is blue.", ZIB_BLUE)


def test_night_condition_accepts_its_common_phrasings():
    assert states_fact("The zib turns blue when it is night.", ZIB_BLUE)
    assert states_fact("During the night, the zib turns blue.", ZIB_BLUE)


def test_clean_reply_strips_unclosed_and_orphan_think_blocks():
    assert clean_reply("<think>The zib hums when", 20) == ""
    assert clean_reply("Okay. <think>second thoughts", 20) == "Okay."
    assert clean_reply("reasoning that never opened</think>The zib hums.", 20) == "The zib hums."


NOISE = Question("Why did the mup spin around?", "", "mup", None)
WORLD_WITH_MUP = WORLD


@pytest.mark.parametrize("reply", [
    "Sometimes the mup just spins around. There is no rule for it.",
    "It just happens sometimes.",
    "No rule here! The mup spins around for no reason.",
])
def test_no_rule_reply_is_accepted_when_it_says_so(reply):
    teacher = StubTeacher(reply=reply)
    assert teacher.explain(NOISE, WORLD, 5).source == "stub" and teacher.fallbacks == 0


@pytest.mark.parametrize("reply", [
    "The mup spins around when it is rainy.",                        # states a rule, says nothing about no rule
    "The tase spins at night.",                                      # hallucinated rule
    "Sometimes it just happens. The tase spins at night.",           # phrase present, rule of another creature
    "It just happens sometimes. The mup glows when it is sunny.",    # invents a rule
    "It just happens sometimes, but at night the mup spins around.", # invents a condition
    "It just happens. The mup hums.",                                # some other effect than the event
    "",
])
def test_no_rule_reply_that_invents_rules_falls_back(reply):
    teacher = StubTeacher(reply=reply)
    answer = teacher.explain(NOISE, WORLD, 5)
    assert answer.source == "fallback" and "no rule" in answer.text and teacher.fallbacks == 1


def test_sit_still_question_may_name_its_own_context():
    question = Question("Why did the mup sit still when it is rainy?", "", "mup", None)
    teacher = StubTeacher(reply="Sometimes the mup just sits still when it is rainy.")
    assert teacher.explain(question, WORLD, 5).source == "stub"


def test_none_or_non_text_replies_fall_back_instead_of_crashing():
    for reply in (None, 5, ["x"]):
        teacher = StubTeacher(reply=reply)
        assert teacher.explain(QUESTION, WORLD, 1).source == "fallback"
        assert teacher.lesson(FACT, WORLD, 1).source == "fallback"


def test_lesson_reply_must_also_name_the_condition():
    teacher = StubTeacher(reply=f"The {FACT.subject} {FACT.effect.present}.")
    assert teacher.lesson(FACT, WORLD, 1).source == "fallback"


def test_ollama_receives_a_seed_from_the_config(monkeypatch):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json)
        return FakeResponse({"message": {"content": FACT.statement()}})

    monkeypatch.setattr(requests, "post", fake_post)
    OllamaTeacher(TeacherConfig(model="tiny", seed=77)).explain(QUESTION, WORLD, 1)
    OllamaTeacher(TeacherConfig(model="tiny")).explain(QUESTION, WORLD, 1)
    assert sent[0]["options"]["seed"] == 77 and sent[1]["options"]["seed"] == TeacherConfig().seed
    assert sent[0]["options"]["temperature"] == 0.7


# ---- Anthropic teacher with a stubbed SDK ---------------------------------------------

class FakeBlock:
    def __init__(self, text, kind="text"):
        self.text, self.type = text, kind


def install_fake_anthropic(monkeypatch, response=None, error=None):
    module = types.ModuleType("anthropic")

    class APIError(Exception):
        pass

    class AuthenticationError(APIError):
        pass

    class RateLimitError(APIError):
        pass

    class APIStatusError(APIError):
        def __init__(self, message, status_code=500):
            super().__init__(message)
            self.message, self.status_code = message, status_code

    class APIConnectionError(APIError):
        pass

    class Messages:
        calls = []

        def create(self, **kwargs):
            Messages.calls.append(kwargs)
            if error:
                raise error(module)
            return response

    class Client:
        def __init__(self, timeout=None):
            self.beta = types.SimpleNamespace(messages=Messages())

    module.AuthenticationError, module.RateLimitError = AuthenticationError, RateLimitError
    module.APIStatusError, module.APIConnectionError, module.Anthropic = APIStatusError, APIConnectionError, Client
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return Messages


def test_anthropic_teacher_returns_text_blocks_and_sends_the_configured_model(monkeypatch):
    from devlm.teacher import AnthropicTeacher
    response = types.SimpleNamespace(stop_reason="end_turn",
                                     content=[FakeBlock("ignored", "thinking"), FakeBlock(FACT.statement())])
    calls = install_fake_anthropic(monkeypatch, response=response).calls
    teacher = AnthropicTeacher(TeacherConfig(backend="anthropic", anthropic_model="claude-test", effort="low"))
    answer = teacher.explain(QUESTION, WORLD, 1)
    assert answer.source == "anthropic" and FACT.statement() in answer.text
    assert calls[-1]["model"] == "claude-test" and calls[-1]["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("make_error, expected", [
    (lambda m: m.AuthenticationError("bad key"), "missing or invalid"),
    (lambda m: m.RateLimitError("slow down"), "rate limit"),
    (lambda m: m.APIStatusError("boom", 500), "API error 500"),
    (lambda m: m.APIConnectionError("net"), "Cannot reach"),
])
def test_anthropic_errors_become_teacher_errors_and_fall_back(monkeypatch, make_error, expected):
    from devlm.teacher import AnthropicTeacher
    install_fake_anthropic(monkeypatch, error=make_error)
    teacher = AnthropicTeacher(TeacherConfig(backend="anthropic"))
    with pytest.raises(TeacherError, match=expected):
        teacher.check()
    assert teacher.lesson(FACT, WORLD, 1).source == "fallback"


def test_anthropic_refusal_is_a_teacher_error(monkeypatch):
    from devlm.teacher import AnthropicTeacher
    install_fake_anthropic(monkeypatch, response=types.SimpleNamespace(stop_reason="refusal", content=[]))
    with pytest.raises(TeacherError, match="declined"):
        AnthropicTeacher(TeacherConfig(backend="anthropic")).check()


def test_anthropic_without_the_package_says_how_to_install(monkeypatch):
    from devlm.teacher import AnthropicTeacher
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(TeacherError, match="requirements-claude"):
        AnthropicTeacher(TeacherConfig(backend="anthropic"))
