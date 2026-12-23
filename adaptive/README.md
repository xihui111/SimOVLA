# Adaptive action prefixes for SmolVLA

[中文原理与伪代码](method_zh.md) · [技术报告 / PDF](report_zh.pdf) · [离线交互复盘 / HTML](review.html) · [Execution loop](closed_loop.py) · [Paired results](contrasts.csv)

**Shorter prefixes improved success on this task.** In the 500-episode replication, the complete scheduler reached 90% versus 70% with the original 50-step execution rule. Fixed 9 reached 94%. The evidence supports frequent replanning. It does not establish a separate gain in success from the feedback rule.

## What changed

All arms use the same frozen KL-S29 update-100 policy on LIBERO Object 0 (alphabet soup into the basket). Each inference generates 50 seven-dimensional actions. At a 20 Hz simulation rate, the original prefix can run for 2.5 simulated seconds. The scheduler changes how many actions are sent before a fresh prediction.

- [Stage detection](scheduler.py) tracks executed gripper commands, lift and finger opening across blocks. The controller never reads object coordinates, contact labels or future observations.
- [Prefix selection](guard.py) normally executes eight steps. Confirmed carrying, sufficient height, a plausible opening and 16 predicted closing commands permit 16 steps.
- **G** can revoke that extension after steps 8–15 if finger opening drifts by at least 3 mm for two consecutive samples or the end effector descends by at least 45 mm from the block peak. **T** only logs the signal. Termination takes priority.

![Flow of the execution loop, with Chinese labels](flow.svg)

## Evaluation

Success counts for each seed use the same 50 scene IDs. The initial run has four arms. The replication adds D, picked using a separate SFT development set to approximate G's call budget. D was within 10% of G's total call count on both replication seeds. Each cell in the last two columns uses only those two seeds.

| Execution rule | 62117 | 63117 | 64117 | Replication success | Calls per episode |
|---|---:|---:|---:|---:|---:|
| A · original 50 | 37 | 33 | 37 | 70/100 | 3.94 |
| B · fixed 8 | 45 | 44 | 47 | 91/100 | 21.24 |
| D · fixed 9 | — | 47 | 47 | **94/100** | 18.28 |
| T · 8/16 | 45 | 44 | 46 | 90/100 | 18.56 |
| G · 8/16 with feedback | 46 | 44 | 46 | **90/100** | 18.90 |

The original RL comparison G−A gained **20 percentage points** in replication (exploratory scene bootstrap interval +12 to +29). The prespecified primary contrast G−B was **−1 point** (−3 to 0). G made 11.0% fewer calls than B (1,890 vs 2,124) and 4.80 times as many as A. Mean execution time fell by 0.51 s versus B in replication but rose by 0.26 s in the initial run. Call savings do not guarantee faster end-to-end execution.

G cut 103 of its 331 extended blocks short. Actions differed from T in 82/100 replication episodes, yet every paired outcome matched T. G−D was −4 points (−11 to +3). These are evaluation seeds for one checkpoint, reusing the same 50 scenes. They do not measure variation across independent training runs or tasks. Keep this evaluation separate from the earlier seven-policy B6 benchmark.

## Inspect the evidence

Download [review.html](review.html) using GitHub's download button and open the file locally. The plots and all 700 episodes are embedded. Select **62117 / 24** to see a successful intervention versus T or **64117 / 38** to see the width alarm two steps after the last recorded contact. The figures use measured trajectories, with heights and widths rounded to millimetres.

| File | Contents |
|---|---|
| [Episodes](episodes.csv) · [G failures](failures.csv) | Per-attempt success, calls, timing, events, contact and executed-action digest |
| [Efficiency](efficiency.csv) · [Stability](stability.csv) | Per-seed and replication metrics, seed-level sample standard deviation |
| [Paired tests](paired_tests.csv) · [Contrasts](contrasts.csv) | Two-sided exact McNemar tests without multiplicity adjustment, paired scene intervals in percentage points |
| [Evidence](evidence) | Per-seed paired records, summaries and baseline checks, plus replication aggregates |

## Run locally

From the repository root with Python 3.12 and NumPy installed, run

~~~bash
python adaptive/test_schedule.py
python adaptive/verify.py
~~~

The first command tests stage tracking, replanning boundaries and feedback priority. The second checks all 700 scored episodes against the per-seed records and reproduces 18 paired comparisons and six scene contrasts. It averages paired differences over the two replication seeds within each scene and resamples 50 scenes 20,000 times with RNG seed 42671. Blank interval bounds denote no variation across the observed scene differences.

These CPU checks need no network or model. The included [evaluation adapter](closed_loop.py) shows the simulator integration and requires the original LIBERO/LeRobot runtime, checkpoint and scene pool for fresh rollouts. The public evidence omits model weights, raw simulator logs and private machine configuration.
