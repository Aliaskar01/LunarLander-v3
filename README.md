# Deep Q Learning for LunarLander v3

**RL26 Endterm Project and Final Presentation**  
**Authors:** Yeszhanov Aliaskar and Altair Zhambyl  
**Contributions:** Both of us participated equally in every part of development. See `CONTRIBUTIONS.md`.

This package implements vanilla DQN in PyTorch, trains three independent agents, and compares their selected policies with Gymnasium's heuristic controller and a uniform random policy. Actual measurements, model weights, a report, slides and a backup video are included. The report reads its numbers from the saved experiment files.

## Start here

1. Read `documents/report.pdf` for the scientific report.
2. Open [Final_Project_Presentation.pptx](Final_Project_Presentation.pptx) for the editable six-slide final presentation and [Defense_Script.md](Defense_Script.md) for the speaking script and questions. The earlier PDF/HTML slides remain in `documents/`.
3. Play [demo/backup_demo.mp4](demo/backup_demo.mp4) for the recorded demonstration or [demo/failed_landings.mp4](demo/failed_landings.mp4) for three selected crash cases. The failure compilation illustrates specific failures; it does not estimate their overall frequency.
4. Inspect `results/comparison.csv` and `results/aggregate.json` for all headline results.
5. Use the commands below to evaluate, demonstrate or reproduce the project.

No external account, API key or network connection is required after dependencies are installed. The local `.venv` and temporary build files are not part of the submission.

## Installation

Tested on Windows x64 with **Python 3.10.9** and CPU execution. Use Python 3.10 for the closest match. The package pins the tested top-level dependencies; `environment.lock.txt` records the complete original training environment. GPU execution is deliberately not used in the submitted experiment.

From this folder in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

After activation, `python` in the commands below refers to the new environment. If PowerShell blocks activation, replace `python` with `.\.venv\Scripts\python.exe`; changing the system execution policy is unnecessary. On Linux/macOS, create the environment with `python3.10 -m venv .venv` and use `.venv/bin/python`. The recorded environment is Windows; other systems may not produce bitwise-identical trajectories.

`Box2D==2.3.10` and `pygame-ce==2.5.7` provide the tested simulator/rendering dependencies. Install the supplied requirements instead of replacing them with an unpinned Gymnasium extra.

## Quick correctness check

```powershell
python -B test_correctness.py
```

The five checks cover Bellman masking, replay storage/capacity, model save/load, disjoint seed sets and repeatable baseline evaluation.

## Evaluate the included models

```powershell
python -B run_all.py --evaluate-only
```

This runs 100 held-out episodes for each of three selected DQN models and each baseline, regenerates figures, and evaluates the three final checkpoints as a secondary diagnostic. It refreshes evaluation results from existing weights, without training. `experiment.py evaluate` runs only the main evaluation stage. Runtime is normally much shorter than full training.

## Live visual demonstration

```powershell
python -B demo.py --episodes 3
```

The default model is `runs/seed_11/best_model.pth`. The choice of training seed 11 was fixed before examining test results. The three demo seeds start at 10000000 and are disjoint from all experiment seeds. Close the demonstration normally after the episodes; Ctrl+C stops a console run if needed.

To show another independently trained agent:

```powershell
python -B demo.py --model runs/seed_22/best_model.pth --episodes 3
```

## Reproduce all three trainings

Use a new directory so the submitted evidence is preserved:

```powershell
python -B reproduce.py --output ../LunarLander_RL26_Reproduction --workers 3
```

Use `--workers 1` to reduce CPU load. Parallel execution launches three independent processes; each uses one PyTorch thread. Every run starts from new random weights and empty replay memory. The fixed budget is 1500 episodes per run. The script then evaluates all methods and regenerates figures. Actual measured training times are in each run's `training_summary.json` and the report. Reproduction can take tens of minutes depending on the machine.

For one independent training in a fresh output folder:

```powershell
python -B experiment.py train --seed 11 --episodes 1500 --output runs/new_seed_11
```

An existing `history.csv` causes a refusal to overwrite the run. The `final_model.pth` checkpoint supports inference; exact interrupted-training resumption is not implemented because replay memory and all random-generator states are not serialized.

For a separate installation smoke test:

```powershell
python -B experiment.py train --seed 1 --episodes 2 --validation-every 2 --output smoke_test
```

This is a functionality check, not part of the reported scientific experiment.

## Experimental protocol

| Item | Setting |
|---|---|
| Environment | Gymnasium LunarLander-v3, discrete actions, default physics |
| Independent training seeds | 11, 22, 33 |
| Training environment seeds | training_seed * 100000 + episode |
| Training budget | 1500 episodes per seed; maximum 1000 steps per episode |
| Validation | 20 fixed episodes, seeds 8000000-8000019, every 100 training episodes |
| Checkpoint selection | Highest validation mean within each run; earliest tie |
| Held-out test | 100 fixed episodes, seeds 9000000-9000099 |
| Test action selection | Greedy, no epsilon exploration |
| Baselines | Gymnasium heuristic and uniform random actions |
| Primary summary | Mean and sample SD of the three DQN run means |

The heuristic contains hand-designed control rules and requires no training. Baselines use the same test scenarios and time limit. Their episode SD is not a between-training-seed SD. Test results never select a checkpoint. A reward of at least 200 is reported as a threshold rate, not labelled as the physical landing success rate. `settled_percent` is an additional simulator outcome and does not guarantee landing inside the pad.

`analyze_final_checkpoints.py` additionally compares each final checkpoint with its validation-selected checkpoint on the same test set. This secondary diagnostic documents training instability and the effect of checkpoint choice. It does not change the main model selection rule or tune hyperparameters. Its outputs are `results/final_checkpoint_comparison.csv`, `results/final_checkpoint_summary.json` and each run's `final_test_episodes.csv`.

## Files

| Path | Contents |
|---|---|
| `agent.py`, `model.py`, `array_replay.py` | DQN, neural network and replay memory |
| `experiment.py` | Training, baseline policies, evaluation and aggregation |
| `run_all.py`, `reproduce.py` | Full experiment and safe reproduction |
| `demo.py` | Live window and MP4 recording |
| `test_correctness.py`, `verify_submission.py` | Algorithm checks and saved-evidence verification |
| `make_figures.py`, `build_materials.py` | Rebuild figures, report and slides from results |
| `runs/seed_11`, `runs/seed_22`, `runs/seed_33` | Config, histories, two checkpoints, test episodes and summaries |
| `logs/` | Actual training console output |
| `results/` | Baseline episodes, comparison table and aggregate statistics |
| `figures/` | Learning, validation, test comparison, distributions and epsilon plots |
| `documents/` | PDF report, PDF/HTML slides, slide source and speaker notes |
| `demo/` | MP4 backup and per-episode metadata |
| `DEFENSE_GUIDE.md` | Presentation plan and individual technical questions |
| `SUBMISSION_CHECKLIST.md` | Mapping from assignment requirements to evidence |
| `project.json`, `CONTRIBUTIONS.md` | Authorship and equal contributions |
| `MANIFEST.sha256` | Integrity hashes of the final package files |

## Rebuild report and video

The submitted PDFs and MP4 are already usable. To regenerate them:

```powershell
python -m pip install -r requirements-artifacts.txt
python -B make_figures.py
python -B build_materials.py
python -B demo.py --episodes 3 --record demo/backup_demo.mp4
python -B verify_submission.py
```

`presentation.html` works offline. Press **P** for presentation mode, arrow keys to navigate, **N** for notes and **F11** for full screen. A standard PDF viewer can show `presentation.pdf` in full-screen mode. The HTML and `slides_source.json` remain editable. There is no dependency on a cloud presentation service.

## Scientific and engineering limitations

Only three training runs and one fixed test set were measured. Validation uses 20 scenarios and can influence selection. Training budgets are equal in episodes rather than transitions. The agent is vanilla DQN; Double DQN and physics stress tests are proposed improvements, not completed experiments. Floating-point differences across systems can alter RL training. Exact full-run reproducibility requires the same code, configuration, dependency builds and hardware behaviour.

## References and provenance

- Gymnasium environment: https://gymnasium.farama.org/environments/box2d/lunar_lander/
- Time-limit handling: https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/
- DQN background: https://arxiv.org/abs/1312.5602
- DQN with a separate target network: https://doi.org/10.1038/nature14236
- Imported heuristic and simulator source: https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/gymnasium/envs/box2d/lunar_lander.py

The package extends the supplied `LunarLander-v3` project. The original checkpoint is not used for the three new training runs. Gymnasium's heuristic is attributed to its upstream authors. AI assistance supported review, automation and preparation of materials; both listed authors are responsible for reviewing and understanding the submission.
