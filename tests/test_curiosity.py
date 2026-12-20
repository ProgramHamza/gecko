import random

from devlm.config import CuriosityConfig
from devlm.curiosity import learning_progress, select_observations, surprise_history, topic_key, why_question
from devlm.memory import EpisodeFactory


def obs(factory, fact_id, surprise, subject="zib", effect=None, context="rainy"):
    effect = effect or f"do {fact_id}"                   # one question text per topic unless a test says otherwise
    return factory.make("observation", f"{subject} {effect}", "world", fact_id=fact_id, surprise=surprise,
                        meta={"subject": subject, "effect": effect, "context": context})


def test_surprise_strategy_picks_most_surprising_and_dedupes():
    f = EpisodeFactory(1)
    today = [obs(f, "a", 1.0), obs(f, "b", 5.0), obs(f, "b", 6.0), obs(f, "c", 3.0)]
    picked = select_observations(today, [], 1, CuriosityConfig(strategy="surprise", questions_per_day=2),
                                 random.Random(0))
    assert [e.fact_id for e in picked] == ["b", "c"]
    assert picked[0].surprise == 6.0


def test_learning_progress_prefers_unseen_then_improving():
    past = []
    for day, (sa, sb) in enumerate([(5, 5), (5, 5), (5, 5), (5, 2), (5, 2), (5, 2)], start=1):
        f = EpisodeFactory(day)
        past += [obs(f, "a", sa), obs(f, "b", sb)]
    f = EpisodeFactory(7)
    today = [obs(f, "a", 5.0), obs(f, "b", 2.0), obs(f, "new", 1.0)]
    cfg = CuriosityConfig(strategy="learning_progress", questions_per_day=3, window=3)
    picked = select_observations(today, past, 7, cfg, random.Random(0))
    # b is improving fast (progress 3.0), which beats the exploration bonus of 1.0 for the unseen topic
    assert [e.fact_id for e in picked] == ["b", "new", "a"]


def test_learning_progress_value():
    points = [(1, 6.0), (2, 6.0), (3, 2.0), (4, 2.0)]
    assert learning_progress(points, day=4, window=2) == 4.0
    assert learning_progress([(4, 1.0)], day=4, window=2) is None


def test_random_strategy_and_empty_pool():
    f = EpisodeFactory(1)
    today = [obs(f, str(i), float(i)) for i in range(5)]
    cfg = CuriosityConfig(strategy="random", questions_per_day=3)
    assert len(select_observations(today, [], 1, cfg, random.Random(1))) == 3
    assert select_observations([], [], 1, cfg, random.Random(1)) == []


def test_noise_events_have_their_own_topic_and_question():
    f = EpisodeFactory(1)
    noise = obs(f, None, 2.0, subject="mup", effect="spin around")
    assert topic_key(noise).startswith("event:mup")
    assert why_question(noise) == "Why did the mup spin around?"
    assert topic_key(noise) in surprise_history([noise])


def history(points_by_topic, days):
    """Past observations: points_by_topic = {fact_id: [surprise per day, ...]} starting at day 1."""
    past = []
    for day in range(1, days + 1):
        f = EpisodeFactory(day)
        past += [obs(f, fid, values[day - 1]) for fid, values in points_by_topic.items()]
    return past


def test_unseen_topics_get_a_bonus_not_absolute_priority():
    past = history({"fast": [5, 5, 5, 1, 1, 1], "flat": [3, 3, 3, 3, 3, 3]}, 6)
    f = EpisodeFactory(7)
    today = [obs(f, "fast", 1.0), obs(f, "flat", 3.0), obs(f, "new", 9.0)]
    small = CuriosityConfig(strategy="learning_progress", questions_per_day=3, window=3, exploration_bonus=0.5)
    large = CuriosityConfig(strategy="learning_progress", questions_per_day=3, window=3, exploration_bonus=10.0)
    assert [e.fact_id for e in select_observations(today, past, 7, small, random.Random(0))] == ["fast", "new", "flat"]
    assert [e.fact_id for e in select_observations(today, past, 7, large, random.Random(0))][0] == "new"


def test_unseen_topic_still_beats_a_stagnant_one_by_default():
    past = history({"flat": [3, 3, 3, 3, 3, 3]}, 6)
    f = EpisodeFactory(7)
    today = [obs(f, "flat", 3.0), obs(f, "new", 1.0)]
    cfg = CuriosityConfig(strategy="learning_progress", questions_per_day=2, window=3)
    assert [e.fact_id for e in select_observations(today, past, 7, cfg, random.Random(0))] == ["new", "flat"]


def test_forgetting_ranks_above_standing_still():
    """Surprise that went UP (negative progress) is something to ask about; flat is not."""
    past = history({"forgot": [1, 1, 1, 4, 4, 4], "flat": [3, 3, 3, 3, 3, 3]}, 6)
    f = EpisodeFactory(7)
    today = [obs(f, "flat", 3.0), obs(f, "forgot", 4.0)]
    cfg = CuriosityConfig(strategy="learning_progress", questions_per_day=2, window=3)
    assert [e.fact_id for e in select_observations(today, past, 7, cfg, random.Random(0))] == ["forgot", "flat"]


def test_noise_topics_are_grouped_by_subject_and_context():
    f = EpisodeFactory(1)
    a = obs(f, None, 2.0, subject="mup", effect="spin around", context="rainy")
    b = obs(f, None, 3.0, subject="mup", effect="jump", context="rainy")
    c = obs(f, None, 3.0, subject="mup", effect="jump", context="night")
    assert topic_key(a) == topic_key(b) != topic_key(c)
    assert len({topic_key(obs(f, None, 1.0, subject=s, context=x)) for s in ("a", "b") for x in ("rainy", "night",
                                                                                                   "fed")}) == 6


def test_sit_still_question_names_its_context_so_questions_differ():
    f = EpisodeFactory(1)
    rainy = obs(f, None, 2.0, subject="sedun", effect="sit still", context="rainy")
    night = obs(f, None, 2.0, subject="sedun", effect="sit still", context="night")
    assert why_question(rainy) == "Why did the sedun sit still when it is rainy?"
    assert why_question(night) == "Why did the sedun sit still at night?"
    assert why_question(obs(f, None, 2.0, subject="mup", effect="spin around")) == "Why did the mup spin around?"


def test_questions_are_deduplicated_by_rendered_text():
    f = EpisodeFactory(1)
    same_a = obs(f, "a", 9.0, effect="hum")
    same_b = obs(f, None, 8.0, effect="hum")                  # a different topic, but the same question text
    other = obs(f, "c", 1.0)
    for strategy in ("surprise", "learning_progress", "random"):
        cfg = CuriosityConfig(strategy=strategy, questions_per_day=2)
        picked = select_observations([same_a, same_b, other], [], 1, cfg, random.Random(0))
        assert len(picked) == 2 and len({why_question(e) for e in picked}) == 2, strategy
    surprise = select_observations([same_a, same_b, other], [], 1, CuriosityConfig(strategy="surprise",
                                                                                   questions_per_day=2),
                                   random.Random(0))
    assert [e.id for e in surprise] == [same_a.id, other.id]


def test_default_exploration_bonus_is_configured():
    assert CuriosityConfig().exploration_bonus == 1.0
