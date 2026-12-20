# Gecko

*Gecko comes from the Japanese* gakkō *(学校), "school".*

Gecko simulates a "child" with a lightweight language model. The model is given
extra, unused parameters, and it trains them on what it discovers in a
controlled world full of random events.

In practice, the child lives in a tiny world, gets curious, asks a bigger model
questions, sleeps to rewrite its own weights, can grow new capacity, and keeps
track of what it knew and when.

The child is [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M):
it speaks simple English but knows almost nothing about the world. The world is
invented (creatures like a *zibo* that hums when it rains), so everything it
learns, it learns here.

## How a day works

1. **Perceive.** The meadow produces ~10 events ("It was rainy. The zibo hummed.").
   Some follow hidden rules, some are random noise. The child scores how
   surprising each one is (its prediction error). It also sees a few everyday
   scenes (`world.scenes_per_day`): something is hidden, moved while its owner
   sleeps, counted, or follows a pattern. They use different objects than the
   milestone tests (their words never appear in the probes), so passing a test
   means the idea transferred. Control run: `world.scene_mode: neutral` replaces
   them with plain meadow sentences of the same number and length (so the amount
   of training text is equal), `none` removes them (debugging only).
2. **Wonder.** Curiosity picks what to ask about: things never seen before first,
   then the things it is currently improving at fastest (learning progress).
3. **Ask.** The child guesses an answer itself, then the teacher (a bigger model)
   explains. The teacher knows the true rules. Its reply is checked: for a rule it
   must name the creature, the effect and the condition (not a negation, not
   another creature's rule), and for a no-rule event it must say there is none;
   anything else is replaced by a scripted answer, and the report counts how
   often. A stricter check means more scripted answers.
4. **Sleep.** New memories, some old ones (replay) and some stories its day-0 self
   wrote (so it keeps its language) are trained into the weights. About 20% of the
   night's new memories (`sleep.holdout_fraction`, only with 5+ new ones) are held
   back and trained the next night. If these held-out memories are still badly
   predicted after sleep, it can switch on a new growth module. (The growth pass
   uses the same texts and number of steps as the main pass.)
5. **Get tested.** Every fact is probed twice (a question and a fill-in sentence),
   always against the creature's other rules as distractors. Fact scores are
   calibrated: each option's log-probability minus its log-probability after a
   neutral prompt, so a word that is simply likely does not win. The report shows
   fill-in, question and both-correct separately. A permanent set of
   never-introduced control creatures (`world.control_facts`, at least 6) shows
   the chance level every day; the control is computed on them only. Self-knowledge
   ("did I know this N days ago?") logs the confusion counts and the share of
   "Yes" answers, and a day with only one correct class has no balanced accuracy
   (answering "No" every time would otherwise score 1.0). The developmental
   milestones: object permanence, false belief, conservation
   and causal induction. Each milestone is a set of matched questions whose
   answers differ, and it only counts if the whole set is right, so favouring one
   word cannot pass. All scored by likelihood, so no instruction following is
   needed.
6. **Remember learning it.** Facts that became known today get an autobiographical
   memory: "On day 6, I learned that when it is rainy, the zibo hums."
7. **Self-knowledge.** It is asked "N days ago, did I know this?" and
   "When did I learn this?", and checked against the real test history.

Everything is logged per day, and the weights are snapshotted every night so you
can talk to any past version.

## Quick start (Ubuntu + NVIDIA GPU)

Three commands:

```bash
git clone https://github.com/ProgramHamza/gecko.git && cd gecko
```
```bash
bash setup.sh
```
```bash
./run.sh start --days 10
```

Then open `runs/first-child/report.html` in a browser.

What each step does:

1. Downloads the code.
2. `setup.sh` (takes a few minutes the first time):
   - creates a Python virtual environment in `.venv`
   - installs PyTorch (the Linux wheels include CUDA) and the other packages
   - runs the unit tests
   - downloads the child model (TinyStories-33M, about 130 MB)
   - installs [Ollama](https://ollama.com) if it is missing (it may ask for your sudo
     password) and pulls the teacher model named in `config.yaml` (`teacher.model`, by default
     Nemotron 3.5 Bolt E4B, about 4 GB)
3. `start` creates the run on first use, then simulates 10 days. Run it again to
   continue from where it stopped.

**Before you start:** check that the NVIDIA driver works. `nvidia-smi` should print
your GPU. You also need `git`, `curl` and Python venv support. If any are missing:
`sudo apt install git curl python3-venv`.

If you don't want Ollama, use `SKIP_OLLAMA=1 bash setup.sh` and set
`teacher.backend: scripted` in `config.yaml`. That teacher gives template answers
and needs no LLM.

### The teacher

| `teacher.backend` | What it is | Setup |
|---|---|---|
| `ollama` (default, Nemotron 3.5 Bolt E4B) | Local model on your GPU, free; its sampling seed is `teacher.seed` | done by `setup.sh` |
| `anthropic` | Claude via the API (default `claude-opus-5-5`), paid per call; cannot be seeded, so such runs are not exactly repeatable | `WITH_CLAUDE=1 bash setup.sh`, then `cp .env.example .env` and put your key in it |
| `scripted` | No LLM, template answers | nothing |

The 33M child and the default 4B teacher (or an 8B one at Ollama's 4-bit
quantisation) fit together in 16 GB of VRAM. The Claude teacher uses low effort and
server-side refusal fallbacks; any failure falls back to the scripted answer and
is counted in the report.

## Running it

```bash
./run.sh start --days 10      # create the run if needed, then live 10 more days
./run.sh status               # where the run is
./run.sh report               # rebuild runs/first-child/report.html
```

`start` is the same as `init` (create the world, the day-0 snapshot and the day-0
tests) followed by `run --days N`. Both are also available on their own. If the
Ollama server is not running (for example after a reboot), start it with
`ollama serve &` or `sudo systemctl start ollama`.

Open `runs/first-child/report.html` in a browser for the learning curve, the
knowledge map (which fact was known on which day), learning-to-learn, the
milestones, self-knowledge, growth events and the diary. Each day also has a
readable page in `runs/first-child/diary/`.

### Talking to it

```bash
./run.sh chat --day 12                     # chat with the day-12 child
./run.sh compare "What does the zibo do when it is rainy?"
./run.sh compare "When it is rainy, the zibo" --choices "hums.|glows.|floats."
```

`compare` asks every saved day the same thing. That is the "five days ago I
wouldn't have known this" view, with the real weights from each day. Start a
chat line with `!` to let it continue text instead of answering a question.
Creature names for your run are printed by `init` and listed in `world.json`.

## Choosing the teacher model

`bench/model_bench.py` tests Ollama models on speed (load time, tokens per
second, how much of the model fits in VRAM) and on a small auto-graded test:
easy and hard math, logic, instruction following, and Gecko's own teacher task.

```bash
source .venv/bin/activate
python -m bench.model_bench --models llama3.1:8b,qwen3:14b,gemma3:27b --pull
```

Results go to `bench/results/` as JSON plus a markdown table. A model that
needs more than `--max-seconds` (default 900) for a single answer is stopped
early. Use `--only hard` to compare big models on the hard questions only.

## Experiments to try

Each run gets its own folder. Copy `config.yaml`, change one thing, and give it
a new `run_name` (or use `--run`):

- **Rewrite vs grow:** `sleep.train_mode: full` vs `growth_only` (base frozen,
  only new modules learn) vs `base_only` with `growth.enabled: false`.
- **No sleep replay:** `replay_ratio: 0` and `rehearsal_ratio: 0`. Watch for
  forgetting in the knowledge map.
- **Curiosity:** `learning_progress` vs `surprise` vs `random`.
- **No autobiography:** `autobiographical: false`. Can it still say when it learned something?
- **Teacher:** a local 8B model vs Claude vs scripted.
- **Learning to learn:** creatures arrive on `arrival_days`. Every cohort is
  judged over the same window after arrival; a fact is learned when it is known
  on 3 days in a row, and unlearned facts are counted (censored), not dropped.
  This is descriptive only: the teacher's explanations are not equal across
  cohorts (the table shows explanations per fact), the world has one seed, and
  the lesson scheduling is not balanced. Do not read it as proof.
- **Bigger child:** `roneneldan/TinyStories-Instruct-33M` or another small causal LM
  (GPT-2, GPT-Neo, Llama-style layouts are supported).

The day-0 run is the baseline, and facts about creatures that have not arrived
yet are only a rough guide; the real chance baseline is the control creatures
above. A run with one seed and one world is an existence demonstration, not
statistics: repeat with other `seed` and `world.seed` values before concluding (see "Running a comparison").

## Running a comparison

`experiments/run_matrix.py` runs the same worlds and seeds under different `world.scene_mode` values
(`developmental`, `neutral` = the matched control, `none`). Replicate k uses `world.seed = 100 + k` and
`seed = 1000 + k` for every condition, so the conditions differ only in the scene mode. Runs use the scripted
teacher and the CPU, and keep only day 0 and the newest snapshot (`snapshots.keep_every` is set very large), so a
finished run needs about 0.6 GB. Each run lives in its own detached tmux session
`gecko_<exp>_<condition>_s<k>` and logs to `logs/<exp>/`.

```bash
source .venv/bin/activate
python -m experiments.run_matrix plan   exp1 --sec-per-day 60   # matrix, config files, disk and time estimate
python -m experiments.run_matrix launch exp1 --dry-run          # the exact commands, nothing executed
python -m experiments.run_matrix launch exp1 --parallel 3 --threads 4
python -m experiments.run_matrix status exp1                    # per run: not started / running / finished / failed
python -m experiments.run_matrix stop   exp1                    # kills only this experiment's sessions
python -m experiments.analyze exp1 --window 7                   # writes experiments/results/exp1/
```

Options shared by the subcommands: `--conditions developmental,neutral,none`, `--replicates 8`, `--days 30`,
`--config config.yaml`. `launch` waits for a free slot and starts the next run until every run is finished or
started (run it inside its own tmux session if you will disconnect); `--once` fills the free slots and exits.
It is safe to repeat: finished runs are skipped and unfinished ones resume from their last finished day. `stop`
only kills the sessions, and the simulation repairs a half-finished day when it is opened again.

`analyze` uses only runs that reached the last day and lists the others as skipped. It writes `per_run.csv`
(last-`window`-day means per run), `daily.csv`, `curves.csv` (mean per condition and day), `summary.md` (means with
95 % bootstrap intervals, paired differences developmental minus neutral and developmental minus none with a
sign-flip permutation p-value) and `analysis_params.json`. These files are not committed. A handful of replicates
of one small world family is not evidence of generality, and the p-values are not corrected for the many metrics.

## What to expect

- Early question-style probes will be weak: TinyStories has never seen "Q: / A:".
  It learns the format from the teacher's answers during sleep.
- Fill-in-the-sentence probes should improve within a few days of a rule being taught.
- "When did I learn this?" depends on the autobiographical memories. "N days ago,
  did I know this?" needs the model to do date arithmetic, which a 33M model will
  likely fail. That is a finding, not a bug, and the log-based answer is reported
  next to it for comparison.
- Some apparent development will be the model imitating story patterns. The
  logs (what it trained on, what changed) are there to separate real learning
  from that.

## Files

```
config.yaml          settings (copied into each run)
devlm/world.py       the meadow: invented creatures, hidden rules, daily events
devlm/child.py       the child model: surprise, scoring, generation, training, snapshots
devlm/growth.py      reserved zero-initialised modules, one per layer
devlm/curiosity.py   what to ask about
devlm/teacher.py     Ollama / Claude / scripted teacher with answer checking
devlm/sleep.py       what to consolidate each night and when to grow
devlm/probes.py      fact and milestone tests
devlm/metacog.py     "did I know this N days ago?" and ground truth
devlm/simulation.py  the daily loop
devlm/report.py      report.html
experiments/         run_matrix.py (multi-seed driver), analyze.py (intervals and paired tests)
runs/<name>/         everything a run produces (gitignored)
```

Run files: `memory.jsonl` (every episode, with day and source), `sleep.jsonl`,
`probes.jsonl`, `metacog.jsonl`, `metrics.jsonl`, `snapshots/day_XXX.safetensors`
(~275 MB each, so a 30-day run with every day kept needs about 8 GB; by default `snapshots.keep_every: 5` keeps
every 5th day plus day 0 and the latest), `diary/`, `run_info.json` (library versions, model and tokenizer
revisions, config hash), `.lock`.

If a run crashes mid-day, run it again: the unfinished day (log lines, a half-written last line, partial
snapshots, its diary page) is discarded and redone. Only one process can work on a run at a time (an exclusive
lock on `.lock`, released by the operating system if the process dies); a second one stops with a clear message.

## Tests

```bash
source .venv/bin/activate
python -m pytest -q --cov=devlm
```

The neural tests use a tiny random GPT-Neo built in memory, so they need no download.
