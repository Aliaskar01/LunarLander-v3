# Final Defense Script

**Project:** Deep Q-Learning for LunarLander-v3  
**Authors:** Yeszhanov Aliaskar and Altair Zhambl  
**Deck:** Final_Project_Presentation.pptx, exactly six slides  
**Suggested duration:** about 7 minutes plus the live demonstration and questions.

Both authors contributed equally and should rehearse every section. The scripts below describe the saved experiment. Proposed improvements are clearly separated from completed work.

## Slide 1: Deep Q-Learning for LunarLander-v3

**Timing:** 40 seconds

Good morning. We are Yeszhanov Aliaskar and Altair Zhambl. Our project studies whether a Deep Q-Network can learn to land a lunar module using rewards from a simulator. The agent observes the lander's motion and chooses one of four engine actions. We compare independently trained agents with a hand-designed heuristic and a random policy. We both contributed equally across implementation, experiments, analysis and presentation preparation. The image shows a real rollout of our saved seed 11 policy. It illustrates the behavior, while our conclusions come from the larger evaluation experiment.

**Speaking cues:**

- Introduce the research question and both authors.
- Explain that the cover image comes from a saved policy rollout and is not statistical evidence.
- Both authors contributed equally across all project areas.

**Evidence:**

- project.json; CONTRIBUTIONS.md
- demo.py; runs/seed_11/best_model.pth
- Fresh simulator screenshot: checkpoint episode 700, demo seed 10000000, step 149.

## Slide 2: Problem and objectives

**Timing:** 60 seconds

The goal is to land near the pad while controlling speed, orientation and engine use. Reinforcement learning fits because an action changes future motion, and the quality of a decision may become clear only several steps later. We do not have labels specifying the correct action. Instead, the simulator supplies observations, rewards and transitions. There are eight observations: position, velocity, angle, angular velocity and two leg-contact indicators. Four discrete actions control the engines. Reward shaping encourages stable progress toward landing and penalizes fuel use. Crashes, leaving the horizontal area or settling terminate the episode. A separate 1000-step time limit truncates it. Our objectives are to learn control, compare it with meaningful baselines and measure variation between independent trainings.

**Speaking cues:**

- Use an engine pulse as an example of an action whose consequences appear later.
- Distinguish observation, action, reward and simulator transition.
- A reward threshold of 200 is different from a physical landing outcome.

**Evidence:**

- documents/report.pdf, page 2
- experiment.py: environment(), episode()
- Gymnasium environment documentation: https://gymnasium.farama.org/environments/box2d/lunar_lander/

## Slide 3: Methodology and technologies

**Timing:** 80 seconds

We implement vanilla DQN in PyTorch. The network receives eight values, passes them through two hidden layers of 128 ReLU units, and outputs four Q-values. These estimate future discounted return for each action. During training we use epsilon-greedy exploration. Replay memory stores up to 100000 transitions, and we sample batches of 64. Adam minimizes Huber loss against a Bellman target from a separate target network. We copy target weights every 1000 optimizer updates. We run three independent training seeds, 11, 22 and 33, for 1500 episodes each. Every 100 episodes we use 20 validation scenarios to select a checkpoint. We then evaluate selected policies on 100 separate test scenarios. The data consist of online simulator transitions and saved episode logs. We use Python, PyTorch, Gymnasium, Box2D and NumPy, with Matplotlib for analysis.

**Speaking cues:**

- Explain that the four outputs are values, not action probabilities.
- Replay reuses experience and reduces dependence on consecutive transitions. The target network changes less frequently.
- The heuristic contains fixed control rules and needs no training. Random actions provide a lower reference.

**Evidence:**

- agent.py: AgentConfig, DQNAgent.learn(), select_action()
- model.py; array_replay.py; requirements.txt
- experiment.py: TRAIN_SEEDS, VALIDATION_SEEDS, TEST_SEEDS, train()
- Mnih et al. (2015), cited in the project report: https://doi.org/10.1038/nature14236

## Slide 4: Architecture and implementation

**Timing:** 80 seconds

The upper diagram shows the learning loop. The policy chooses an action, the environment returns the next observation and reward, and replay memory stores the transition. A sampled batch feeds the DQN update, which changes the policy weights. We mask the future-value term only for true termination. At a time limit we still bootstrap. The lower workflow separates learning, validation and testing. For seed 11, we evaluated 15 candidate checkpoints on the same 20 validation scenarios. Episode 700 had the highest validation mean, 263.19, so we saved it as the selected model. Training still continued to episode 1500. The selected model then achieved 258.36 on the separate test set. We did not use test scores to choose it. Saved configurations, weights and CSV logs make the experiment inspectable and reproducible.

**Speaking cues:**

- Follow the arrows around the interaction and learning loop.
- Seed 11: episode 700 won on validation mean 263.19. The test mean 258.36 was measured after selection.
- Keeping test scenarios out of selection avoids adapting the model choice to the test set.

**Evidence:**

- experiment.py: train(), evaluate_all(), source_hashes()
- agent.py; array_replay.py; test_correctness.py
- runs/seed_11/validation.csv; training_summary.json; test_summary.json
- Validation seeds 8000000-8000019. Test seeds 9000000-9000099. Training seeds use run_seed*100000 + episode.

## Slide 5: Results and evaluation

**Timing:** 90 seconds

Each policy uses the same 100 test scenarios. The selected DQN policies average 246.06 return across three runs, with a sample standard deviation of 35.66 across the three run means. The heuristic averages 237.37, and random actions average -177.83. DQN is competitive in average return, but the seed results vary. Seeds 11 and 22 reach 200 in 97 and 99 percent of episodes, while seed 33 reaches it in only 61 percent. The DQN average threshold rate is 85.67 percent, compared with 89 percent for the heuristic. There is no contradiction: average return uses the size of every score, while a threshold counts only whether it reaches 200. Seed 33's below-threshold episodes average 133.40, whereas the heuristic's below-threshold episodes average minus 31.01. More frequent but milder shortfalls can coexist with a higher mean. We do not claim statistical superiority from three seeds.

**Speaking cues:**

- The error quantity on the slide is sample SD across three run means, not episode SD or a confidence interval.
- Lower threshold frequency is an aggregate result driven mainly by seed 33. Seeds 11 and 22 beat the heuristic on both shown metrics.
- Below 200: seed 33 has 39 episodes averaging 133.40, heuristic has 11 averaging -31.01. The threshold ignores how severe a shortfall is.

**Evidence:**

- results/comparison.csv; results/aggregate.json
- runs/seed_11/test_episodes.csv; runs/seed_22/test_episodes.csv; runs/seed_33/test_episodes.csv
- results/heuristic_episodes.csv; results/random_episodes.csv
- Means and sample SD recomputed from raw episode rewards. DQN aggregate weights each training run equally.

## Slide 6: Conclusion and future improvements

**Timing:** 70 seconds, followed by the live demonstration

We built a reproducible DQN experiment with three independent trainings, meaningful baselines, saved results and a working visual demonstration. The selected policies are competitive with the heuristic, but learning is unstable. A secondary evaluation of the final checkpoints gives only 108.16 plus or minus 67.62 across run means. This comparison did not change the checkpoint-selection rule. Our study also has only three training seeds, a small validation set and default physics. Equal episode budgets produce different numbers of transitions. Next, we would use five seeds, larger validation sets and a fixed transition budget. We would also test wind and gravity changes, then compare Double DQN or a lower learning rate under the same protocol. These are proposed experiments. We will now run the saved policy visually, with the backup recording available if needed.

**Speaking cues:**

- Checkpoint selection helps, but the final-checkpoint diagnostic exposes unstable learning.
- Five seeds, robustness experiments and Double DQN are future work, not completed results.
- Switch to the terminal for the live demo. Explain engine actions and cumulative reward without treating one rollout as proof.

**Evidence:**

- results/final_checkpoint_summary.json; results/final_checkpoint_comparison.csv
- documents/report.pdf, page 6; README.md
- demo.py; demo/backup_demo.mp4; demo/backup_demo.json

## Live demonstration checklist

Before the examination, install the README dependencies and test the command on the presentation laptop. From the project folder, with its environment activated:

```powershell
python -B demo.py --episodes 3
```

The default model is the validation-selected seed 11 checkpoint. Demo seeds 10000000-10000002 are separate from training, validation and test. This selection was fixed before examining test results. Explain engine activation and cumulative reward. The agent uses a greedy policy and does not learn during the demonstration.

If the live window fails, play `demo/backup_demo.mp4`. The supplied recording contains three consecutive scenarios and lasts about 22 seconds. Keep it locally available. A short demo illustrates behavior and cannot replace the 100-episode evaluation.

## Possible teacher questions and answers

### 1. Why is reinforcement learning suitable?

Actions influence later motion and landing outcomes. The simulator gives rewards and transitions, so the agent can learn without labelled optimal actions.

### 2. Why choose DQN?

LunarLander has continuous observations but only four discrete actions. A neural network can estimate an action value for each choice without a tabular enumeration of states.

### 3. Is DQN model-free and off-policy?

Yes. It learns values from sampled experience without learning an explicit dynamics model. Replay can contain actions from earlier exploratory policies, while the target uses a greedy action value.

### 4. What do the network outputs mean?

They are four estimates of expected discounted future return, one per action. They are not probabilities. Greedy evaluation chooses the largest value.

### 5. What exactly is the Bellman target?

`y = r + 0.99 * (1 - terminated) * max_a Q_target(next_state, a)`. Huber loss compares this target with the policy network value for the action actually taken.

### 6. Why distinguish termination from truncation?

True termination ends future return. A 1000-step TimeLimit ends the rollout without creating an absorbing physical terminal state, so our target keeps its bootstrap term at truncation.

### 7. Why use replay and a target network?

Replay reuses experience and reduces dependence on consecutive transitions. The target network holds the target estimator fixed between copies, reducing immediate feedback between predictions and targets.

### 8. What are the main hyperparameters?

Two 128-unit ReLU layers, gamma 0.99, Adam learning rate 0.001, Huber loss, replay capacity 100000, batch size 64, target copy every 1000 optimizer steps and gradient norm clipping at 10. Epsilon starts at 1, multiplies by 0.995 after each episode and stops at 0.01.

### 9. What reward does the environment use?

Reward uses changes in a potential based on position, speed, angle and leg contact, with engine-use penalties. The terminal reward is set to -100 for a crash or horizontal exit, or +100 when the body settles. The report gives the complete shaping expression.

### 10. Which data or dataset did you use?

We generated transitions online in Gymnasium LunarLander-v3. There is no external labelled training dataset and no notebook-based training pipeline in the submission. Histories and per-episode evaluations are saved as CSV files.

### 11. Why are three training seeds different from three test seeds?

Each training seed starts a new network and replay buffer and changes exploration, replay sampling and training environments. Test seeds only change the scenarios for an already trained policy. Three independent trainings meet the assignment minimum.

### 12. How did you choose seed 11's checkpoint?

We trained for all 1500 episodes and checked 20 fixed validation scenarios every 100 episodes. The maximum mean was 263.1903 at episode 700. Episode 1400 scored 258.1418 and episode 1500 scored 11.6443 on validation. Strict improvement replaced the saved model, so an exact tie would keep the earlier checkpoint. The selected model scored 258.3646 on the separate test set.

### 13. Why keep validation and test scenarios separate?

If we picked a checkpoint using test returns, selection would adapt to that particular test set and make the final score optimistic. Validation handles selection. The untouched test set evaluates the resulting choice. A small validation set can still cause selection overfitting.

### 14. Can a higher mean coexist with reaching 200 less often?

Yes. Mean return uses magnitudes; threshold frequency binarizes each episode. Our DQN aggregate is 246.06 return and 85.67% reaching 200; the heuristic is 237.37 and 89%. Seed 33 drives the lower DQN threshold rate. Its 39 below-threshold episodes average 133.40, while the heuristic's 11 below-threshold episodes average -31.01.

### 15. What does 246.06 +/- 35.66 mean?

Take the mean over 100 test episodes for each of the three DQN models. Then average those three means and compute their sample standard deviation, using denominator n-1. The result is not a confidence interval. Within-policy episode SD is a different statistic.

### 16. Does return >= 200 prove a safe landing?

No. It is a reward threshold. We separately record crashes, exits, settled bodies and time limits. Even a settled body does not necessarily mean landing between the flags.

### 17. Why is the heuristic a meaningful baseline?

It uses fixed feedback rules based on position and velocity and can land without training. It is a strong domain-informed comparator. We import it from Gymnasium and do not claim to have invented it. Random actions provide an additional lower reference.

### 18. Is the comparison fair?

All policies use the same observation and action spaces, physics, 100 test scenarios and episode limit. Training and development costs are not matched. We compare the learned selected policies with a pre-existing heuristic.

### 19. Why not use the final checkpoint?

DQN learning can deteriorate. The selected checkpoints average 246.06 return, while a secondary evaluation of final checkpoints averages 108.16 +/- 67.62 across run means. The selection rule was validation-based and fixed before testing. The secondary analysis documents instability rather than changing that rule.

### 20. What explains the instability?

The observed curves establish that performance fluctuates. Possible contributors include changing bootstrap targets, value overestimation and optimization sensitivity. We did not run controlled ablations that identify a single cause, so these remain hypotheses.

### 21. How would Double DQN differ?

Double DQN uses the online network to choose the maximizing next action and the target network to evaluate that action. Our implementation uses the target network for both operations. We propose Double DQN as an untested comparison to reduce overestimation.

### 22. How can the results be reproduced?

Install the pinned dependencies, run `python -B test_correctness.py`, and evaluate existing weights with `python -B run_all.py --evaluate-only`. For fresh independent trainings use `python -B reproduce.py --output ../LunarLander_RL26_Reproduction --workers 3`. Different hardware or library builds can change floating-point trajectories.

### 23. Can training resume exactly from a saved model?

No. Checkpoints contain networks and optimizer state, but not replay contents and every random-generator state. Exact reproduction starts from scratch.

### 24. What did each team member contribute?

Yeszhanov Aliaskar and Altair Zhambl contributed equally across the project areas, as recorded in CONTRIBUTIONS.md. Both should be able to explain the complete method and evaluation.

### 25. What changed from the original project?

The submission adds separate training/validation/test scenarios, three independent trainings, heuristic and random baselines, validation-based selection and raw test records. It also handles TimeLimit bootstrapping separately from true termination and includes reproducibility instructions and demonstration materials.

### 26. Can you claim DQN is statistically better than the heuristic?

No. The observed mean is 8.69 points higher on this test set, but only three training seeds and one fixed scenario set support the comparison. We describe the selected policies as competitive and report the variability and weaker threshold rate.

## Quick numerical reference

| Policy | Mean return | Episode SD | Return >= 200 | Selected episode |
|---|---:|---:|---:|---:|
| DQN seed 11 | 258.36 | 39.71 | 97% | 700 |
| DQN seed 22 | 273.94 | 29.15 | 99% | 1200 |
| DQN seed 33 | 205.87 | 70.15 | 61% | 500 |
| Heuristic | 237.37 | 110.95 | 89% | Not applicable |
| Random | -177.83 | 110.21 | 0% | Not applicable |

DQN aggregate: **246.06 +/- 35.66**, with SD across three run means. Mean threshold rate: **85.67% +/- 21.39 percentage points**, also across runs.

Secondary final-checkpoint aggregate: **108.16 +/- 67.62**, using the same held-out test set after training. This diagnostic did not change checkpoint selection.

Validation range: **8000000-8000019**. Test range: **9000000-9000099**. Training environments: **training_seed * 100000 + episode**.

Recomputed evidence comes from `results/aggregate.json`, `results/comparison.csv`, each run's training and validation history, and the per-episode test CSV files.
