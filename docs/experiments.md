# Experimental results and protocol

The formal Task0 B6 data are separate from the later Task1 and short-run studies. Each exported evaluation row carries its model, scene, evaluation seed, success, and step count.

## Task0 and KL ablation

![Task0 fixed tests for KL, NoKL and SFT](../assets/figures/task0-b6.png)

Task0 asks the arm to pick up the alphabet soup can and put it in a basket. B6 evaluates seven policies on 50 initial states and 10 policy-evaluation seeds per state. Each candidate and SFT have the same paired denominator of 500. KL uses a fixed SFT reference with coefficient 0.01, and NoKL sets that coefficient to zero. The original KL runs stop at 100 updates, and their NoKL partners use the corresponding logical group caps 129, 120 and 123. Actual interaction budgets differ. Episode counts and step traces can be read back from the [Task0 table](../results/tables/task0_eval.csv). The six fixed policies exceed SFT in aggregate and have individual pair regressions.

## Task1 repeated training

![Task1 fixed evaluation and paired gains and losses](../assets/figures/task4-seeds-and-pairs.png)

Task1 asks the arm to put cream cheese in a basket. Pilot uses initial IDs 0–2, train 3–29, Monitor 30–39 and Test 40–49. All three seeds share the SFT start and use 60 groups of four. Monitor seeds are 43117 and 44117. Test seeds are 45117 and 46117. For each case, reset seed equals the evaluation seed plus state ID, and the policy seed adds a further 100,000. The original study paired observation and control fingerprints, resets and common ODE noise. Monitor is used to check the run and lock the endpoint before Test.

| Training seed | Valid updates | Homogeneous groups | Steps | Test |
| --- | ---: | ---: | ---: | ---: |
| 17 | 51 | 9 | 47,529 | 13/20 |
| 29 | 50 | 10 | 46,917 | 13/20 |
| 43 | 51 | 9 | 47,629 | 14/20 |

S17 and S29 have equal Test counts, and some successes occur on different pairs. Against SFT, 8 original successes carry through each training seed. Against Task0 KL-S29 the gained/lost counts are 5/3, 5/3 and 6/3. The 60 evaluations across three policies share the same 20 pairs. [Evaluation rows](../results/tables/task1_eval.csv) · [Paired summary](../results/accepted.json) · [Training curves](../assets/figures/task4-training.png) · [Group rows](../results/tables/task4-training-groups.csv)

## Bounded grasp diagnosis

![Four real lift trajectories with a fixed vertical action override](../assets/figures/task3-lift-and-contact.png)

Task0 KL-S29, four pre-selected cases, one baseline and one treatment per case. The treatment suppresses positive Z for three fixed steps after historical gripper-object contact. Twelve positive vertical action components change. The baseline files equal both original B6 and D29 action files. The treatment's executed actions were checked against the requested actions and window. The eight runs total 1,669 steps. Both arms succeed on 2/4, peak lift falls in all four cases, and contact duration moves in different directions across cases. [Case rows](../results/tables/task3-pairs.csv)

## Synchronized profiling and ABBA

![Stage timings, four ABBA group-rate measurements and whole trainer totals](../assets/figures/task5-profile-and-abba.png)

Each short run has 4 groups, 16 episodes and 3,143 confirmed control steps. The profile uses CUDA synchronization and records CUDA-related policy and update sections, plus OSMesa rendering nested inside environment steps. In profile groups 2–4, render takes 246.229 of 283.687 environment-step seconds. Render takes 359.217 of 617.006 seconds in the full synchronized trainer. Use the unsynchronized comparison runs for throughput.

ABBA order is OMP4, OMP2, OMP2, OMP4. Median groups/hour pools each arm's six groups after dropping group 1 of each run. OMP4 and OMP2 reach 29.155 and 29.370 groups/hour, respectively. They reach 5.211 and 5.161 confirmed control steps/second over the full trainers. ABBA preserves recorded actions, reset identities, rewards and update audit. The +0.74% throughput gain and the +11.52 s aggregate trainer change both fail the planned performance gates. [ABBA rows](../results/tables/task5-performance.csv) · [Profile stage data](../results/tables/task5-profile-stages.csv)
