# Gecko: plan from here (11 Dec 2026)

## Where things stand

Done and pushed to GitHub (ProgramHamza/gecko):
- Gecko is cloned on marek-mega-pc in `~/gecko`, and `setup.sh` ran cleanly.
- All 99 tests pass on the PC, including the 8 GPU tests. The child model runs on the RTX 5070 Ti.
- A real 2-day run with the llama3.1 teacher worked end to end (run `smoke`). One simulated day takes about 1.5 seconds.
- Fixed: the development tests were at 100% from day 0, because the model just repeated the first container it heard. They now use matched question sets whose answers flip. The day-0 child now scores 0 on object permanence, conservation and cause-and-effect, and 0.5 on false belief, so there is room to develop.
- Added `bench/` (model benchmark, candidate list, download-and-test script).

Still running on the PC (tmux session `bench`):
- Downloading 19 models from Hugging Face (about 480 GB at about 60 MB/s, so 2–3 hours) and benchmarking each one as it arrives.
- Progress: `~/gecko/bench/results/pull.log` and `~/gecko/bench/run_all.log`.
- Stop it with `tmux kill-session -t bench`.

## Next steps

0. **Audit fixes (done)**: calibrated probes and permanent control creatures, honest metacognition, disjoint scenes with a neutral control, validated teacher replies, keyed RNG streams and provenance in `run_info.json`, crash recovery with a run lock, held-out growth trigger, shared-window learning-to-learn. Multiple seeds (F12): the driver and analysis exist (step 5), the runs themselves are open. Still open: balanced lesson scheduling for learning-to-learn, a GPU run to check bf16 determinism.

1. **Scenes in the world** (done, kept for the record).
   - Add small everyday events in which creatures hide, move and count seeds, plus morning/evening routines, so the child can learn the milestone abilities from experience.
   - Use different objects and containers than the tests, so a pass shows transfer, not memorization.
   - Put it in a new `devlm/scenes.py`, controlled by `world.scenes_per_day`, where 0 gives a control run.
   - Check every place that filters by episode kind: memory, sleep, curiosity, diary.
   - Tests first.

2. **Teacher speed setting.**
   - Add `teacher.think` to the config, so thinking models (Qwen3, gpt-oss) can answer the child without long reasoning.
   - Check on the PC that llama3.1 accepts the setting.

3. **Benchmark results.**
   - When `bench` finishes, read `bench/results/summary.md`.
   - Pick the teacher: the best score on the teacher task among models that answer in a few seconds.
   - Name the smartest model whose hard answers stay within 1–5 minutes.
   - Models that failed to download or load (new architectures this Ollama version may not support) get noted and retried or replaced.

4. **Set the chosen teacher** in `config.yaml`, run the tests, and push.

5. **The real run (multi-seed comparison).**
   - Tooling exists: `experiments/run_matrix.py` (plan, launch, status, stop) and `experiments/analyze.py`; see "Running a comparison" in the README.
   - First experiment (`exp1`): three conditions (`developmental`, `neutral`, `none`) x 8 paired replicates (`world.seed` 100+k, `seed` 1000+k), scripted teacher, CPU, 30 days, two snapshots kept per run.
   - Measured on the PC (CPU, 2 threads, nice 19, GPU and other jobs busy): about 2 min 45 s to initialise a run (200 rehearsal stories and the day-0 tests), then 17 s for day 1 and 22 to 24 s for day 2. Only two days were run, so later days are an extrapolation.
   - Open: choose `--parallel` and `--threads` for the machine at the time and re-measure with a short run (`plan --sec-per-day`).
   - Open: run it, analyse it, and read the paired differences against the control creatures' chance level.
   - Open: the same matrix with an LLM teacher, and a GPU run to check bf16 determinism.

6. **Report back** with:
   - the benchmark table
   - the chosen models
   - what the child learned
   - anything that looks wrong

## Not doing without asking

- Installing anything system-wide on the PC (needs your sudo).
- Deleting downloaded models or runs.
