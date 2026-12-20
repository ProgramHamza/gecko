"""Neural tests on a tiny randomly initialised GPT-Neo (no download). Skipped if torch is missing."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from devlm.child import TinyChild  # noqa: E402
from devlm.config import ChildConfig, GrowthConfig  # noqa: E402
from devlm.growth import GrowableMLP, install_growth  # noqa: E402
from devlm.protocols import TrainSpec  # noqa: E402

pytestmark = pytest.mark.torch

SPEC = TrainSpec(mode="full", learning_rate=3e-3, growth_learning_rate=3e-3, epochs=15, batch_size=4, grad_clip=1.0)


def byte_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    vocab["<|endoftext|>"] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>",
                                                pad_token="<|endoftext|>")


def tiny_model(vocab_size):
    torch.manual_seed(0)
    config = transformers.GPTNeoConfig(vocab_size=vocab_size, hidden_size=32, num_layers=2, num_heads=2,
                                       attention_types=[[["global", "local"], 1]], max_position_embeddings=128,
                                       window_size=32, intermediate_size=64)
    return transformers.GPTNeoForCausalLM(config)


def make_child(growth=True):
    tokenizer = byte_tokenizer()
    model = tiny_model(len(tokenizer))
    manager = install_growth(model, GrowthConfig(bottleneck=8)) if growth else None
    return TinyChild(model, tokenizer, ChildConfig(max_length=96, generation_tokens=5), manager, torch.device("cpu"))


def test_inactive_and_fresh_growth_do_not_change_outputs():
    child = make_child()
    ids = torch.tensor([[5, 6, 7, 8]])
    before = child.model(ids).logits
    assert child.grow() and child.active_modules() == 1
    after = child.model(ids).logits
    assert torch.allclose(before, after)
    assert all(isinstance(b.mlp, GrowableMLP) for b in child.model.transformer.h)


def test_growth_order_is_top_down_and_bounded():
    child = make_child()
    assert child.grow() and child.grow() and not child.grow()
    assert child.growth.summary() == [True, True]
    with pytest.raises(ValueError):
        install_growth(child.model, GrowthConfig())


def test_training_lowers_surprise_on_what_was_learned():
    child = make_child()
    text = "When it is rainy, the zibo hums."
    before = child.surprise([text])[0]
    result = child.train([text] * 4, SPEC, seed=1)
    assert result.steps > 0 and child.surprise([text])[0] < before
    assert not any(p.requires_grad for p in child.model.parameters())


def test_growth_only_training_leaves_base_weights_untouched():
    child = make_child()
    base = [p.detach().clone() for p in child.model.transformer.wte.parameters()]
    assert child.train(["x"], TrainSpec(**{**SPEC.__dict__, "mode": "growth_only"})).steps == 0
    child.grow()
    child.train(["a b c d"], TrainSpec(**{**SPEC.__dict__, "mode": "growth_only", "epochs": 2}))
    after = list(child.model.transformer.wte.parameters())
    assert all(torch.equal(a, b) for a, b in zip(base, after))


def test_score_choices_prefers_trained_continuation():
    child = make_child(growth=False)
    child.train(["The zibo hums."] * 8, SPEC, seed=2)
    hums, sings = child.score_choices("The zibo", [" hums.", " sings."])
    assert hums > sings


def test_generate_returns_text():
    assert isinstance(make_child().generate("Once"), str)


def test_save_and_load_round_trip(tmp_path):
    child = make_child()
    child.grow()
    child.train(["hello there"], SPEC, seed=3)
    path = tmp_path / "snap.safetensors"
    child.save(path)
    expected = child.surprise(["hello there"])
    other = make_child()
    other.load(path)
    assert other.active_modules() == 1
    assert other.surprise(["hello there"]) == pytest.approx(expected, rel=1e-5)
    with pytest.raises(FileNotFoundError):
        other.load(tmp_path / "missing.safetensors")


def test_snapshot_from_a_different_growth_config_is_rejected(tmp_path):
    path = tmp_path / "snap.safetensors"
    make_child(growth=True).save(path)
    with pytest.raises(ValueError, match="does not match"):
        make_child(growth=False).load(path)


# ---- reproducibility ---------------------------------------------------------------

def test_generate_with_a_seed_is_reproducible_and_leaves_the_global_random_state_alone():
    child = make_child()
    first = child.generate("Once upon", max_new_tokens=12, seed=5)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    again = child.generate("Once upon", max_new_tokens=12, seed=5)
    assert again == first
    assert torch.equal(torch.get_rng_state(), state)          # the seed was scoped to the call
    others = {child.generate("Once upon", max_new_tokens=12, seed=s) for s in range(6)}
    assert len(others) > 1                                     # different seeds do change the text


def test_reseed_makes_unseeded_sampling_repeatable():
    child = make_child()
    child.reseed(11)
    a = child.generate("Once upon", max_new_tokens=10)
    child.reseed(11)
    assert child.generate("Once upon", max_new_tokens=10) == a


def test_empty_prompt_is_rejected_and_empty_text_has_no_surprise():
    child = make_child()
    with pytest.raises(ValueError, match="non-empty"):
        child.generate("")
    assert child.surprise([""]) == [0.0]
    scores = child.surprise(["", "a b c", "   "])
    assert scores[0] == 0.0 and scores[2] == 0.0 and scores[1] > 0.0


def test_provenance_names_the_model_and_device():
    info = make_child().provenance()
    assert info["device"] == "cpu" and info["parameters"] > 0 and "model_commit" in info


# ---- robustness (audit B) ------------------------------------------------------------

def test_batches_without_supervised_tokens_are_skipped_instead_of_giving_nan():
    child = make_child()
    nothing = child.train(["a"] * 4 + [""], SPEC)                   # one token or none: nothing to predict
    assert nothing.steps == 0 and nothing.first_epoch_loss is None and nothing.last_epoch_loss is None
    mixed = child.train(["a", "hello there", "b"], TrainSpec(**{**SPEC.__dict__, "epochs": 2, "batch_size": 1}))
    assert mixed.steps == 2 and mixed.first_epoch_loss is not None and mixed.first_epoch_loss == mixed.first_epoch_loss
    assert not any(p.requires_grad for p in child.model.parameters())


def test_param_groups_use_the_right_learning_rates(monkeypatch):
    child = make_child()
    child.grow()
    captured = {}
    real = torch.optim.AdamW

    def spy(groups, **kwargs):
        captured["groups"] = list(groups)
        return real(captured["groups"], **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", spy)
    spec = TrainSpec(mode="full", learning_rate=1e-3, growth_learning_rate=5e-3, epochs=1, batch_size=2,
                     grad_clip=1.0)
    child.train(["hello world", "good night"], spec)
    groups = {g["lr"]: {id(p) for p in g["params"]} for g in captured["groups"]}
    assert set(groups) == {1e-3, 5e-3}
    adapters = {id(p) for p in child.growth.adapter_parameters()}
    active = {id(p) for p in child.growth.active_parameters()}
    assert groups[5e-3] == active and not groups[1e-3] & adapters
    assert groups[1e-3] | groups[5e-3] <= {id(p) for p in child.model.parameters()}


def test_growth_only_leaves_every_non_adapter_parameter_bit_identical():
    child = make_child()
    child.grow()
    adapters = {id(p) for p in child.growth.adapter_parameters()}
    before = {n: p.detach().clone() for n, p in child.model.named_parameters() if id(p) not in adapters}
    child.train(["a b c d e f", "hello there friend"], TrainSpec(**{**SPEC.__dict__, "mode": "growth_only",
                                                                    "epochs": 3}))
    for name, param in child.model.named_parameters():
        if id(param) not in adapters:
            assert torch.equal(param, before[name]), name
    moved = [p for p in child.growth.active_parameters() if p.abs().sum() > 0]
    assert moved                                                # the active module did learn something


def test_bf16_autocast_on_cpu_trains_with_finite_loss(monkeypatch):
    child = make_child()
    monkeypatch.setattr(child, "_autocast", lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    result = child.train(["The zibo hums."] * 4, SPEC, seed=4)
    assert result.steps > 0 and result.last_epoch_loss == result.last_epoch_loss
    assert all(torch.isfinite(p).all() for p in child.model.parameters())


def test_score_choices_handles_prompts_longer_than_the_context():
    child = make_child(growth=False)
    long_prompt = "x" * 400 + " The zibo"                      # byte tokens: far past max_length 96
    child.train(["The zibo hums."] * 8, SPEC, seed=2)
    scores = child.score_choices(long_prompt, [" hums.", " sings.", " a much longer continuation than the others."])
    assert len(scores) == 3 and all(s == s and s != float("inf") for s in scores)
    assert child.score_choices("The zibo", [" hums."])[0] > child.score_choices("The zibo", [" sings."])[0]


def test_tied_weights_stay_tied_after_load_and_outputs_match(tmp_path):
    child = make_child()
    wte, head = child.model.transformer.wte.weight, child.model.lm_head.weight
    assert wte.data_ptr() == head.data_ptr()
    child.train(["hello there"] * 3, SPEC, seed=3)
    child.save(tmp_path / "s.safetensors")
    other = make_child()
    other.load(tmp_path / "s.safetensors")
    assert other.model.transformer.wte.weight.data_ptr() == other.model.lm_head.weight.data_ptr()
    ids = torch.tensor([[5, 6, 7, 8]])
    assert torch.allclose(child.model(ids).logits, other.model(ids).logits, atol=1e-5)


def test_save_is_atomic_and_cleans_up_after_a_failure(tmp_path, monkeypatch):
    child = make_child()
    path = tmp_path / "snap.safetensors"
    child.save(path)
    before = path.read_bytes()
    assert [p.name for p in tmp_path.iterdir()] == ["snap.safetensors"]

    def failing(model, filename):
        with open(filename, "wb") as handle:
            handle.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr("devlm.child.save_model", failing)
    with pytest.raises(OSError):
        child.save(path)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["snap.safetensors"]


def test_context_longer_than_the_model_is_refused():
    tokenizer = byte_tokenizer()
    with pytest.raises(ValueError, match="positions"):
        TinyChild(tiny_model(len(tokenizer)), tokenizer, ChildConfig(max_length=200), None, torch.device("cpu"))


def test_a_real_child_inside_a_simulation_grows_on_held_out_loss(tmp_path):
    import dataclasses
    from devlm.config import config_from_dict
    from devlm.run_files import read_jsonl, run_paths
    from devlm.simulation import Simulation, initialise_run
    from devlm.teacher import ScriptedTeacher

    cfg = config_from_dict({
        "run_name": "torch-sim", "runs_dir": str(tmp_path / "runs"), "seed": 3,
        "world": {"seed": 5, "starting_creatures": 2, "arrival_days": [2], "observations_per_day": 4,
                  "scenes_per_day": 1},
        "sleep": {"epochs": 1, "batch_size": 4, "rehearsal_pool": 3, "max_items": 20, "learning_rate": 1e-3},
        "teacher": {"backend": "scripted", "lessons_per_day": 2},
        "curiosity": {"questions_per_day": 2},
        "probes": {"metacog_lags": [1], "milestone_variants": 1},
        "child": {"max_length": 96, "generation_tokens": 5},
        "growth": {"grow_loss_threshold": 0.0, "min_days_between_growth": 1, "bottleneck": 8},
        "snapshots": {"keep_every": 1},
    })
    paths = run_paths(cfg.runs_dir, cfg.run_name)
    child = make_child()
    initialise_run(cfg, paths, child)
    sim = Simulation.open(cfg, paths, child, ScriptedTeacher())
    sim.run(2)
    sleeps = read_jsonl(paths.sleep)
    assert any(r["grew"] for r in sleeps)                       # threshold 0: held-out loss is always above it
    grown = next(r for r in sleeps if r["grew"])
    assert grown["steps_growth"] == grown["steps_main"] > 0 and grown["heldout_n"] >= 1
    assert child.active_modules() >= 1
    assert paths.snapshot(2).exists() and not list(paths.snapshots.glob("*.tmp"))
    resumed = make_child()
    Simulation.open(cfg, paths, resumed, ScriptedTeacher()).run(1)
    assert paths.snapshot(3).exists()
