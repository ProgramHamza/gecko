from bench.model_bench import ModelResult, TaskResult, build_tasks, final_answer, is_choice, is_number, markdown_table, three_lowercase_words


def test_final_answer_takes_last_marker_and_ignores_thinking():
    reply = "<think>ANSWER: 3</think> Working... ANSWER: 4\nmore text\nANSWER: **42**."
    assert final_answer(reply) == "42"
    assert final_answer("no marker") == ""


def test_number_and_choice_checks():
    assert is_number("1081")("1,081 apples")
    assert is_number("5")("$5")
    assert not is_number("5")("50")
    assert is_choice("B")("B) Wednesday") and is_choice("B")("(b)")
    assert not is_choice("B")("A")


def test_three_words():
    assert three_lowercase_words("deep blue water")
    assert not three_lowercase_words("Deep blue water.")
    assert not three_lowercase_words("deep blue")


def test_task_set_is_complete_and_self_consistent():
    tasks = build_tasks()
    groups = {t.group for t in tasks}
    assert groups == {"easy", "hard", "logic", "instruct", "teacher"}
    assert len({t.id for t in tasks}) == len(tasks)
    teacher = next(t for t in tasks if t.group == "teacher")
    assert teacher.system and "TRUE rules" in teacher.system


def test_summary_and_table():
    result = ModelResult("m", gen_tokens_per_s=50.0,
                         tasks=[TaskResult("a", "easy", True, 2.0, 10, "1"), TaskResult("b", "hard", False, 4.0, 20, "x")])
    summary = result.summary()
    assert summary["score"] == 0.5 and summary["max_seconds"] == 4.0
    assert summary["groups"] == {"easy": "1/1", "hard": "0/1"}
    assert "| m | 0.5 |" in markdown_table([summary])


def test_load_summaries_round_trips_saved_results(tmp_path):
    import json
    from dataclasses import asdict
    from bench.model_bench import load_summaries
    result = ModelResult("hf.co/x/y:Q4", tasks=[TaskResult("a", "easy", True, 1.0, 5, "1")])
    (tmp_path / "x.json").write_text(json.dumps(asdict(result)), encoding="utf-8")
    assert load_summaries(tmp_path) == [result.summary()]
