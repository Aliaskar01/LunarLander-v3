# Final presentation and individual defense

Authors: Yeszhanov Aliaskar and Altair Zhambl. Both contributed equally and should be prepared to answer every question below.

## Suggested presentation timing

Allow approximately 8-10 minutes plus questions, unless the examiner specifies a different duration.

1. Problem and why RL fits: 1 minute.
2. Observation, actions, reward and termination: 1 minute.
3. DQN, replay and target network: 2 minutes.
4. Independent seeds, validation selection and baselines: 1 minute.
5. Measured results and variability: 1-2 minutes.
6. Live demonstration: 1 minute.
7. Limitations and improvements: 1 minute.

Use `documents/speaker_notes.txt` with the 11-slide deck. The report contains the exact experimental values. Do not memorize only one successful demonstration.

## Demonstration procedure

Before the exam, install the pinned dependencies on the presentation laptop and run `python -B test_correctness.py`. Test `python -B demo.py --episodes 3` on the same display setup you will use. Keep `demo/backup_demo.mp4` locally available and verify that it plays without the internet.

During the demonstration, explain the engine actions and the purpose of the observation. The agent follows a greedy policy and does not update its weights. A poor individual episode does not invalidate the average result; explain the variability rather than hiding it. If the live window cannot open, play the backup video and show the associated saved results.

## Questions both authors should be ready to answer

**Why reinforcement learning?** Engine actions affect future position, velocity and landing outcomes. The simulator provides rewards and transitions, so the agent can improve through interaction without labelled optimal actions.

**Why DQN?** The actions are discrete and the observations are continuous. A neural network approximates Q values without enumerating all continuous states in a table.

**What are the inputs and outputs?** Eight observations: x, y, horizontal/vertical velocity, angle, angular velocity and two leg-contact flags. Four outputs estimate the return of the four engine choices.

**Is this model-free, on-policy or off-policy?** Model-free and off-policy. It uses sampled transitions rather than an explicit dynamics model, and can learn a greedy target from older epsilon-greedy behaviour in replay.

**What is the Bellman target?** `r + gamma * (1 - terminated) * max_a Q_target(next_state, a)`. Gamma is 0.99. A true terminal transition has no future-value contribution.

**Why not use truncated in the terminal mask?** A TimeLimit ends data collection without making the physical state an absorbing terminal state. Keeping the bootstrap term avoids treating an arbitrary time cap as zero future value.

**Why use replay?** Uniformly sampled mini-batches reuse experience and reduce the dependence on consecutive transitions. Sampling is without replacement within one mini-batch.

**Why a target network?** It holds the target estimator fixed between copies, reducing immediate feedback between predicted values and their training targets. We copy weights every 1000 optimizer steps.

**How does epsilon change?** It starts at 1.0, is multiplied by 0.995 after each episode, and never falls below 0.01. Evaluation is greedy regardless of the saved epsilon.

**Why three seeds?** New seeds change initialization, exploration, replay sampling and training scenarios. This measures variability of the learning process. Running one fixed model on three sets of evaluation episodes would not satisfy independent training.

**How is the final checkpoint selected?** Every 100 episodes we evaluate on 20 validation seeds. The highest mean wins, with the earlier checkpoint winning a tie. The 100 final test seeds do not participate in selection.

**What does mean plus/minus SD mean?** Compute a mean test return for each of the three DQN agents, then take the mean and sample standard deviation of those three values. The per-policy episode SD in the table describes within-policy variability and is a different quantity.

**Why is the heuristic a meaningful baseline?** It uses feedback rules based on position and velocity and can perform controlled landings without training. It tests whether learned control is competitive with a simple domain-informed solution. It is imported from Gymnasium and properly attributed.

**What is fair in the comparison?** All policies use the same observation and action spaces, test seeds and time limit. The heuristic is not matched in development or training cost, which is explicitly a limitation.

**Does return >= 200 mean a safe landing?** It is a reward threshold, not direct physical evidence. We also record crashes, exits, settled bodies and time limits. A settled body need not be inside the pad.

**Why can the result fluctuate?** Different initial conditions, stochastic forces, imperfect value estimates and unstable learning can all change outcomes. A mean does not guarantee success in every episode.

**What did you change from the original project?** Corrected time-limit bootstrapping, separated seed sets, added three independent runs, added heuristic/random baselines, selected checkpoints with validation, saved per-episode test results, pinned dependencies and produced the report and demonstration.

**What would you improve?** Add two more training seeds, a larger validation set, wind/gravity robustness tests and a controlled Double DQN comparison. These are proposals, not results already measured.

**Can training resume exactly from a checkpoint?** No. The submitted weights and optimizer state support inspection and inference, but exact continuation additionally requires replay contents and all RNG states. Reproduction starts from scratch.

**What do the authors each own?** Both authors participated equally across all development areas. Both should explain the whole project; the contribution statement does not divide technical knowledge into isolated sections.

## Avoid unsupported claims

Do not say that the agent always lands, that the task is solved under all physics settings, that a single demo proves performance, or that three runs establish statistical superiority. Report the actual comparison even if the heuristic is stronger. Explain the limits of the data directly.
