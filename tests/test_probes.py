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


def test_two_probes_per_fact_with_the_right_answer():
    items = fact_probes(WORLD)
    assert len(items) == 2 * len(WORLD.facts)
    for item in items:
        fact = WORLD.fact(item.fact_id)
        assert item.choices[item.answer] == f" {fact.effect.present}."
        assert len(set(item.choices)) == len(item.choices) == 4
    assert fact_probes(WORLD) == items


def test_qa_and_cloze_prompts():
    qa, cloze = fact_probes(WORLD)[:2]
    fact = WORLD.facts[0]
    assert qa.prompt == f"Q: {fact.question()}\nA: It"
    assert cloze.prompt == fact.cloze_prompt()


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
