from devlm.config import WorldConfig
from devlm.world import World, _REAL_WORDS, build_world


def make(**kw):
    return build_world(WorldConfig(**kw))


def test_world_is_deterministic():
    assert make(seed=1) == make(seed=1)
    assert make(seed=1).names() != make(seed=2).names()


def test_creatures_and_facts():
    world = make(starting_creatures=3, arrival_days=(5, 9), rules_per_creature=2)
    assert len(world.creatures) == 5
    assert len(world.facts) == 10
    assert len(set(world.names())) == 5
    assert not set(world.names()) & _REAL_WORDS
    assert [c.introduced_day for c in world.creatures] == [1, 1, 1, 5, 9]
    for creature in world.creatures:
        effects = [f.effect_base for f in world.facts_for(creature.name)]
        assert len(effects) == len(set(effects))


def test_introduced_facts_follow_arrivals():
    world = make(starting_creatures=1, arrival_days=(4,))
    assert len(world.introduced_facts(3)) == 2
    assert len(world.introduced_facts(4)) == 4


def test_day_events_are_reproducible_and_consistent():
    world = make()
    assert world.day_events(3) == world.day_events(3)
    for day in range(1, 12):
        for ev in world.day_events(day).events:
            if ev.fact_id:
                fact = world.fact(ev.fact_id)
                assert fact.subject == ev.subject
                assert fact.effect_base == ev.effect_base
                assert fact.condition_key == ev.context_key
                assert f"The {ev.subject} {fact.effect.past}." in ev.text


def test_arrival_day_has_an_introduction():
    world = make(starting_creatures=1, arrival_days=(4,))
    intros = [e for e in world.day_events(4).events if e.kind == "introduction"]
    assert [e.subject for e in intros] == [world.creatures[1].name]
    assert all(e.kind != "introduction" for e in world.day_events(5).events)


def test_absent_creatures_never_appear():
    world = make(starting_creatures=1, arrival_days=(6,))
    late = world.creatures[1].name
    for day in range(1, 6):
        assert all(e.subject != late for e in world.day_events(day).events)


def test_round_trip():
    world = make()
    assert World.from_dict(world.to_dict()) == world


def test_sentences():
    fact = make().facts[0]
    assert fact.statement().endswith(".") and fact.subject in fact.statement()
    assert fact.question().startswith("What does the ")
    assert fact.statement().startswith(fact.cloze_prompt())
    assert fact.statement_clause()[0].islower() and not fact.statement_clause().endswith(".")


def _scenes(world, days=range(1, 13)):
    return [ev for day in days for ev in world.day_events(day).events if ev.kind == "scene"]


def test_scenes_per_day_and_control_run_without_scenes():
    world = make(scenes_per_day=3)
    assert all(sum(e.kind == "scene" for e in world.day_events(d).events) == 3 for d in range(1, 6))
    assert not _scenes(make(scenes_per_day=0))


def test_scenes_do_not_change_the_observations():
    with_scenes, without = make(scenes_per_day=3), make(scenes_per_day=0)
    for day in range(1, 8):
        keep = lambda w: [e for e in w.day_events(day).events if e.kind != "scene"]
        assert keep(with_scenes) == keep(without)


def test_scenes_are_reproducible_complete_sentences():
    world = make(scenes_per_day=3)
    assert _scenes(world) == _scenes(world)
    for ev in _scenes(world):
        assert "{" not in ev.text and ev.text.endswith(".")
        assert ev.fact_id is None and ev.effect_base is None


def test_every_scene_kind_appears_and_names_creatures():
    world = make(scenes_per_day=4)
    texts = " ".join(ev.text for ev in _scenes(world))
    for marker in ("hid", "looked", "spread", "Every time"):
        assert marker in texts
    assert any(name in texts for name in world.names())


def test_scene_story_is_consistent_for_the_false_belief_case():
    from devlm.scenes import make_scene
    import random
    for seed in range(30):
        text = make_scene("false_belief", random.Random(seed), "mena", "tase")
        first, last = text.index("in the "), text.rindex("in the ")
        assert first != last                   # starts in one place, ends in the other


def test_scene_vocabulary_is_disjoint_from_the_tests():
    from devlm.probes import _CONTAINERS
    from devlm.scenes import HIDING_PLACES, OBJECTS
    tested = {c for pair in _CONTAINERS for c in pair} | {"stone", "berry", "pebble"}
    assert not ({p for pair in HIDING_PLACES for p in pair} | {o[0] for o in OBJECTS}) & tested


def test_old_world_files_without_scenes_still_load():
    data = make().to_dict()
    del data["scenes_per_day"]
    assert World.from_dict(data).scenes_per_day == 0


# ---- permanent control creatures (never introduced) ----------------------------------

def test_control_creatures_exist_from_day_zero_and_are_never_introduced():
    world = make(seed=4)
    assert len(world.control_facts) >= 6
    real_names = set(world.names())
    control_names = {c.name for c in world.control_creatures}
    assert control_names and not control_names & real_names
    for day in range(0, 40):
        assert not {f.id for f in world.control_facts} & {f.id for f in world.introduced_facts(day)}
        assert all(ev.subject not in control_names for ev in world.day_events(day).events)
        assert not control_names & {c.name for c in world.present(day)}


def test_control_effects_and_conditions_are_balanced_against_the_real_facts():
    from collections import Counter
    world = make(seed=4)
    real_effects = Counter(f.effect_base for f in world.facts)
    control_effects = Counter(f.effect_base for f in world.control_facts)
    assert all(control_effects[e] <= real_effects[e] for e in control_effects)
    real_conditions = Counter(f.condition_key for f in world.facts)
    assert all(real_conditions[c] > 0 for c in {f.condition_key for f in world.control_facts})
    for creature in world.control_creatures:
        effects = [f.effect_base for f in world.control_facts if f.subject == creature.name]
        assert len(effects) == len(set(effects)) == 2


def test_controls_do_not_change_the_real_world():
    with_controls, without = make(seed=4, control_facts=6), make(seed=4, control_facts=0)
    assert with_controls.creatures == without.creatures and with_controls.facts == without.facts
    assert without.control_facts == ()
    for day in range(1, 6):
        assert with_controls.day_events(day) == without.day_events(day)


def test_world_lookup_finds_control_facts_and_round_trips():
    world = make(seed=4)
    control = world.control_facts[0]
    assert world.fact(control.id) == control and world.facts_for(control.subject)
    assert World.from_dict(world.to_dict()) == world


def test_old_world_files_without_controls_still_load():
    data = make().to_dict()
    del data["control_creatures"], data["control_facts"]
    assert World.from_dict(data).control_facts == ()
