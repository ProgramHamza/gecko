from devlm.config import WorldConfig
from devlm.probes import (MILESTONES, ProbeItem, ProbeResult, fact_probes, known_facts, milestone_probes,
                          milestone_scores, run_probes, score_item)
from devlm.world import build_world

WORLD = build_world(WorldConfig(seed=11))


class FixedScores:
    def __init__(self, scores):
        self.scores = scores

    def score_choices(self, prompt, choices):
        return self.scores[: len(choices)]


class PromptScores:
    """Returns different scores for the real prompt and for the neutral prompt."""

    def __init__(self, real, neutral):
        self.real, self.neutral = real, neutral

    def score_choices(self, prompt, choices):
        return list(self.neutral if "creature" in prompt else self.real)[: len(choices)]


def test_two_probes_per_fact_with_the_right_answer():
    items = fact_probes(WORLD)
    assert len(items) == 2 * (len(WORLD.facts) + len(WORLD.control_facts))
    for item in items:
        fact = WORLD.fact(item.fact_id)
        assert item.choices[item.answer] == f" {fact.effect.present}."
        assert len(set(item.choices)) == len(item.choices) == 4
    assert fact_probes(WORLD) == items


def test_qa_and_cloze_prompts():
    qa, cloze = fact_probes(WORLD)[:2]
    fact = WORLD.facts[0]
    assert qa.prompt == f"Q: {fact.question()}\nA: The {fact.subject}"
    assert cloze.prompt == fact.cloze_prompt()


def test_qa_prompt_does_not_collide_with_the_trained_it_just_happens_reply():
    assert not any(i.prompt.endswith("A: It") for i in fact_probes(WORLD))


def test_every_fact_probe_has_the_creatures_other_rules_as_distractors():
    for item in fact_probes(WORLD):
        fact = WORLD.fact(item.fact_id)
        others = {f" {f.effect.present}." for f in WORLD.facts_for(fact.subject) if f.id != fact.id}
        assert others and others <= set(item.choices), item.id


def test_distractors_still_cover_creatures_with_many_rules():
    world = build_world(WorldConfig(seed=3, rules_per_creature=4))
    for item in fact_probes(world):
        fact = world.fact(item.fact_id)
        others = {f" {f.effect.present}." for f in world.facts_for(fact.subject) if f.id != fact.id}
        assert others <= set(item.choices) and len(set(item.choices)) == len(item.choices)


def test_control_facts_are_probed_on_the_same_terms():
    ids = {i.fact_id for i in fact_probes(WORLD)}
    assert {f.id for f in WORLD.control_facts} <= ids and {f.id for f in WORLD.facts} <= ids


def test_neutral_prompts_remove_the_creature_and_the_condition():
    for item in fact_probes(WORLD):
        fact = WORLD.fact(item.fact_id)
        assert item.neutral_prompt
        assert fact.subject not in item.neutral_prompt
        assert fact.condition.when not in item.neutral_prompt


def test_scores_are_calibrated_against_the_neutral_prompt():
    item = ProbeItem("x", "fact", "p", (" a.", " b.", " c."), answer=0, fact_id="f", neutral_prompt="creature")
    # raw prefers the wrong, very probable choice; calibration removes that prior
    result = score_item(PromptScores(real=[-2.0, -1.0, -3.0], neutral=[-4.0, -1.0, -3.0]), item)
    assert result.correct and result.chosen == 0 and abs(result.margin - 2.0) < 1e-9
    assert result.raw_correct is False and abs(result.raw_margin + 1.0) < 1e-9
    record = result.to_record(4)
    assert record["raw_correct"] is False and record["raw_margin"] == -1.0 and record["chance"] == 1 / 3


def test_items_without_a_neutral_prompt_keep_raw_scores():
    item = ProbeItem("x", "milestone:m", "p", (" a.", " b."), answer=1)
    result = score_item(FixedScores([0.1, 0.9]), item)
    assert result.correct and result.raw_correct is True


def test_object_permanence_q0_mentions_the_second_creature_neutrally():
    for v in range(3):
        q0 = [i for i in milestone_probes(WORLD, 3) if i.id == f"object_permanence/{v}/0"][0]
        q1 = [i for i in milestone_probes(WORLD, 3) if i.id == f"object_permanence/{v}/1"][0]
        b = WORLD.names()[(v + 1) % len(WORLD.names())]
        assert b in q0.prompt and b in q0.choices[2] and b in q1.prompt
        assert f"{b} took" not in q0.prompt and "took" not in q0.prompt      # nothing happened to the stone


def test_milestones_cover_every_template():
    items = milestone_probes(WORLD, variants=2)
    assert len(items) == 2 * sum(len(questions) for questions in MILESTONES.values())
    assert all("{" not in i.prompt and all("{" not in c for c in i.choices) for i in items)
    assert len({i.id for i in items}) == len(items)


def test_each_milestone_set_has_answers_that_flip():
    """A model that always prefers one answer string must fail at least one question in every set."""
    items = milestone_probes(WORLD, variants=3)
    sets: dict[str, list] = {}
    for item in items:
        sets.setdefault(item.id.rsplit("/", 1)[0], []).append(item)
    for set_id, members in sets.items():
        correct_texts = {m.choices[m.answer] for m in members}
        assert len(correct_texts) > 1, set_id


def test_milestone_variants_swap_objects():
    items = [i for i in milestone_probes(WORLD, variants=2) if i.category == "milestone:false_belief"]
    first, second = items[0], items[len(items) // 2]
    assert first.choices != second.choices


def test_score_item_marks_correct_and_margin():
    item = ProbeItem("x", "fact", "p", (" a.", " b.", " c."), answer=1, fact_id="f")
    good = score_item(FixedScores([0.1, 0.9, 0.3]), item)
    assert good.correct and abs(good.margin - 0.6) < 1e-9
    bad = score_item(FixedScores([0.9, 0.1, 0.3]), item)
    assert not bad.correct and bad.chosen == 0
    assert len(run_probes(FixedScores([1, 0, 0]), [item, item])) == 2


def test_fact_known_only_if_every_probe_is_right():
    results = [ProbeResult("a/qa", "fact", "a", True, 1, 0), ProbeResult("a/cloze", "fact", "a", True, 1, 0),
               ProbeResult("b/qa", "fact", "b", True, 1, 0), ProbeResult("b/cloze", "fact", "b", False, -1, 1)]
    assert known_facts(results) == {"a": True, "b": False}
    assert known_facts([r.to_record(3) for r in results]) == {"a": True, "b": False}


def test_milestone_scores_need_the_whole_set_right():
    results = [ProbeResult("object_permanence/0/0", "milestone:object_permanence", None, True, 1, 0),
               ProbeResult("object_permanence/0/1", "milestone:object_permanence", None, True, 1, 2),
               ProbeResult("object_permanence/1/0", "milestone:object_permanence", None, True, 1, 0),
               ProbeResult("object_permanence/1/1", "milestone:object_permanence", None, False, -1, 0)]
    assert milestone_scores(results) == {"object_permanence": 0.5}
