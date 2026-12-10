# Think–Act World Models

**Experiment 1: how do evidence quantity and repeated refinement affect a vision-conditioned code world model?**

This repository contains the method, runnable experiment harness, exported RoboDojo observations, model-generated Python predictors, saved predictions, evaluator labels, and results from a two-task pilot. The author model is **`gpt-6.2-astra`**, requested through Codex CLI with **low reasoning effort**.

The model estimates external-object state from calibrated RGB and writes code to predict object motion under a supplied robot action sequence. We vary **how many recorded trajectories it sees** and **how many times it revises the code using the same evidence**.

**This is inference-time code construction/refinement, not SFT or RL.** The model does not choose robot actions in this experiment. The simulator does not run again between refinement rounds. “Think” means another opportunity to inspect the fixed evidence and revise the submitted model; “Act” here is represented only by the amount of precollected interaction evidence.

## At a glance

| Item | Setting |
|---|---|
| Environment | RoboDojo, captured using Isaac Sim 5.1 |
| Tasks | `store_tools_in_toolbox`, `build_tower` |
| Model | Requested ID `gpt-6.2-astra`; CLI; low reasoning; no independently resolved checkpoint |
| Evidence | 1, 2, or 4 recorded trajectories, nested within each repeat |
| Repeats | 3 independent model-generation chains per evidence count; shared datasets |
| Refinement | Initial submission v0, then v1–v8; evidence remains fixed |
| Python | Up to 3 restricted calculation requests per version; at most 4 model calls per version |
| Held-out test | 4 trajectories per task; unseen placements, including 2 action-shift cases |
| Total | 18 chains × 9 versions × 4 tests = **648 evaluations** |
| Output validity | **639 valid, 9 invalid**; no missing evaluation cells |
| Main metric | Mean **3D Euclidean future-position error in cm** |

The dataset contains **16 unique simulated episodes**, not 648 independent episodes. Repeated generations and repeated evaluations share these episodes.

## What happens in one chain?

```mermaid
flowchart LR
    E[Fixed evidence: RGB + calibration + robot readings + actions] --> M[Model proposes state and Python predictor]
    M --> P[Optional restricted Python calculations]
    P --> M
    M --> S[Save submitted version]
    S --> R[Revise or retain using the same evidence]
    E --> R
    R --> S
    S --> X[Separate extraction from held-out INITIAL images]
    X --> C[Execute frozen predictor with test action sequence]
    C --> Q[Evaluator computes errors]
    G[Hidden simulator object labels] --> Q
```

1. Select a fixed evidence subset for the chain. Each evidence episode supplies three initial camera views and four later observed instants, with robot readings, camera calibration, and the full commanded action sequence.
2. Ask the model to choose its own internal state variables, estimate their initial values, and write a reusable predictor. **v0 already sees the selected evidence trajectories, including their later images.** It is not a task-description-only baseline.
3. The model may call a restricted Python calculator, inspect its output, and revise before submission. This calculator receives only the evidence JSON and the model's provisional submission; no simulator, object labels, filesystem, network, or image arrays.
4. Execute the submission on the first evidence episode. The next refinement receives the preceding submission and its execution result/status, alongside the same visual evidence. A successful execution returns the model's own predicted readouts; it does **not** supply simulator object coordinates or a ground-truth error.
5. Repeat up to eight refinements. Only the preceding submission/execution persists between versions; within-version Python history is available during that version. Keeping the code unchanged is explicitly allowed.
6. Evaluate every saved version independently on the four held-out episodes. These outcomes are never returned to the model.

An evidence count of 4 means four recorded experiences, **not best-of-4 model selection**. A repeat is another generation chain, not another dataset. The primary result retains the submitted version; retrospective minimum error is not an implemented selection policy.

## What can the model see?

| Information | Evidence/refinement | Held-out initialization | Evaluator |
|---|---:|---:|---:|
| Initial RGB, three calibrated cameras | ✓ | ✓ | ✓ |
| Robot proprioception and camera calibration | ✓ | Initial readings only | ✓ |
| Commanded action sequence | ✓ | Passed to the frozen predictor | ✓ |
| Later evidence RGB and sampled robot readings | ✓ | ✗ | ✓ |
| Numerical external-object position labels | ✗ | ✗ | ✓ |
| Held-out future images or numerical error | ✗ | ✗ | ✓ |
| Depth, segmentation, contact/force labels, simulator API | ✗ | ✗ | Not model inputs |

The **held-out state-extraction call** sees initial images, initial robot readings, and the frozen submission. It does not receive test outcomes. After extraction, the harness passes the test actions to the frozen code. During prediction there are no new images or measured future robot states.

## State, actions, and prediction target

The model chooses the internal state schema: object positions, orientations, velocities, attachment modes, grip offsets, contact hypotheses, or other useful variables. The evaluator fixes only the readout contract and object identities.

```python
def predict(state, robot_state, actions, query_steps):
    # Return one predicted state for each requested step.
    ...

def readout(state):
    # Required object IDs; physical coordinates in meters.
    return {object_id: [x, y, z] for object_id in object_ids}
```

The target is the **world-axis-aligned bounding-box center of the complete object mesh**, including occluded geometry. It is not the visible pixel centroid, center of mass, asset origin, or grasp point. This convention matters when comparing estimated and simulator positions.

| Quantity | Convention |
|---|---|
| World coordinates | x right, y away from robot, z up; meters |
| Camera extrinsics | Camera-to-world, OpenGL camera axes; convert to OpenCV before projection |
| Robot pose | `[x, y, z, w, qx, qy, qz]` |
| Commands | Two-arm absolute end-effector poses or six joint angles, plus gripper commands |
| Gripper | 1 open, 0 closed |
| Control interval | 0.04 s / 25 Hz; commanded targets need not be physically achieved |
| Toolbox horizon | 334 steps = 13.36 s |
| Tower horizon | 409 steps = 16.36 s |

The submission also contains `state_extraction_instructions` and `reinitializable_paths`. On a new placement, only these allowed state fields can change; code and other parameters remain frozen. Schema/type changes and modifications outside those paths are rejected and retained as invalid evaluations.

## Data split and experimental grid

Each task has evidence layouts **013–016** and held-out layouts **017–020**. Within repeat `r`, the evidence order is shuffled with seed `20261208 + r`; counts 1/2/4 are prefixes of that same order. Thus the subsets are nested within a repeat.

Held-out 017/018 use the standard action sequence. In 019/020, commanded wrist x targets shift by **+1 cm after step 75**; gripper and joint commands are unchanged. These are tests of placement/action transfer within the captured task context, not arbitrary new tasks.

Test queries are steps `[25, 75, 150, 300, final]`. The evidence package contains an initial frame and four later frames; its query grid also includes those observed instants. Exact grids and budgets are in each task's [protocol](results/build_tower/protocol.json).

## Results

![Computation and evidence landscape](figures/joint_landscape.png)

Each cell averages valid evaluations from **3 generation repeats × 4 shared test cases**. Lower error is better. Cells with invalid predictions show their valid count; invalid outputs are never assigned zero error.

![Paired change from each chain's initial submission](figures/joint_change.png)

The change plot compares a version against v0 on the **same chain/test pairs valid in both versions**. This avoids mistaking a changed valid-case subset for improvement. See [cell values](figures/landscape_cells.csv) and the [moving-object plot](figures/joint_moving.png).

Observed in this pilot:

- Additional refinement does not consistently lower held-out prediction error.
- Tower improves in some chains. For the two-evidence condition, the first-revision drop is dominated by one repeat: **0.959 → 0.303 cm**, versus **0.600 → 0.547** and **0.774 → 0.773 cm** in the other repeats.
- Toolbox has little sustained improvement. In one chain, the code is identical between versions 4 and 5, but a changed extracted wrench state crosses a grasp threshold and produces a very different future trajectory.
- These observations do not establish an irreducible error floor or prove that additional computation is generally harmful.

**Important confound:** initial test state is re-extracted separately for every version. Curves therefore combine changes to code, changes to extraction instructions, and extraction variability. A regression is not automatically a worse dynamics program. [Two concrete code/state examples](docs/CASE_STUDIES.md) explain this distinction.

## Metrics

For object `o` at query `t`, position error is `100 * ||predicted_position[o,t] - true_position[o,t]||_2`. We average over objects and queries within a case, then over valid cases/repeats in a heatmap cell. This is **not coordinate-wise MAE** and **not robot task success rate**.

| Metric | Meaning |
|---|---|
| `position_cm` | Mean future 3D Euclidean position error |
| `initial_cm` | Mean initial position-estimation error |
| `displacement_cm` | Error between predicted and true displacement vectors, each measured from its own initial position |
| `moving_position_cm` | Future-position error restricted to objects whose true displacement exceeds 1 cm at any scored instant |
| `estimated_stationary_cm` | Baseline: keep each visually estimated initial position fixed |
| `oracle_stationary_cm` | Diagnostic baseline: keep each true initial position fixed; never provided to the model |

Initial and displacement errors **do not add algebraically** to position error because these metrics use vector norms.

## Quick start: inspect and reproduce without model calls

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
# Activate .venv using your shell's normal command, then:
python -m pip install -r requirements.txt
python scripts/verify_results.py
python scripts/plot_landscape.py
python -m unittest discover -s robodojo_worldmodel -p "test_*.py"
```

`verify_results.py` re-scores all 648 saved evaluations against the supplied evaluator labels and checks the exported artifact hashes. It makes no API calls. The plotting script writes recreated figures to `verification-output/figures/`, preserving the archived figures in `figures/`. To also execute valid saved predictors with their saved extracted states:

```bash
python scripts/verify_results.py --execute
```

That command reproduces the numerical code-execution stage, not the stochastic LLM generation or extraction stage. Treat the Python evaluator as a capability-restricted research runner, not a hardened sandbox for arbitrary hostile code.

## Run new model generations

This requires an authenticated Codex CLI whose interface supports the flags used by `robocasa_visual/proprio_cli.py`, plus access to the requested model ID. The archived model alias is not a promise of universal or permanent availability. CLI system context and account limits are part of the experimental interface.

Prepare a **new directory** from the included exported episodes, then run the grid:

```bash
python robodojo_worldmodel/prepare_joint_primary.py data/packets runs/experiment1
python robodojo_worldmodel/joint_scaling.py grid --folder runs/experiment1/store_tools_in_toolbox
python robodojo_worldmodel/joint_scaling.py grid --folder runs/experiment1/build_tower
```

The grid launches up to three generation chains concurrently and can incur substantial model usage. To begin with one initial candidate and its four test initializations:

```bash
python robodojo_worldmodel/joint_scaling.py run --folder runs/experiment1/build_tower --count 1 --repeat 0 --rounds 0
python robodojo_worldmodel/joint_scaling.py evaluate --folder runs/experiment1/build_tower --count 1 --repeat 0 --rounds 0
python robodojo_worldmodel/joint_scaling.py score --folder runs/experiment1/build_tower
```

`evaluate` includes new model calls for state extraction. `score` reads saved predictions and evaluator labels only. A partial run reports missing cells. Do not overwrite `results/`, silently resample failed generations, or feed test scores back into revision prompts. A protocol/model change should produce a new run directory.

## Repository map

```text
robodojo_worldmodel/       experiment loop, preparation, execution, scoring, tests
robocasa_visual/           minimal retained CLI/schema adapters (historical module names)
state_prediction_pipeline/ shared restricted Python runtime
data/packets/             16 exported episodes: initial images/actions, evidence images, labels
results/<task>/           protocols, aggregate scores, every submitted version and test prediction
figures/                  heatmaps, PDFs, cell-level CSV and score-file hashes
analysis/                 saved offline state-substitution diagnostic
scripts/                  offline result verification and plotting
docs/                     concrete cases and release/provenance notes
provenance/               SHA-256 manifest for copied original artifacts
```

For example, [this submission](results/store_tools_in_toolbox/chains/e4_r1/round_04/submission.json) is the second generation repeat with four evidence episodes, after four revisions. Its [Python code](results/store_tools_in_toolbox/chains/e4_r1/round_04/predictor.py), [test initial state](results/store_tools_in_toolbox/chains/e4_r1/round_04/heldout/layout_018/state.json), and [predictions](results/store_tools_in_toolbox/chains/e4_r1/round_04/heldout/layout_018/prediction.json) are separate files.

## Scope, provenance, and next experiment

The release includes exported observations needed to rerun this study and all submitted predictor/state/prediction artifacts. It does not include the simulator installation, proprietary/shared asset trees, full raw videos, credentials, or raw CLI reasoning/event logs. Original scores retain aggregate usage accounting; exact token budgets were not matched across conditions. See [release notes](docs/RELEASE.md).

This is a **two-task pilot**, not a general benchmark result or an official RoboDojo policy-success evaluation. Model IDs are requested aliases. The data do not establish information saturation, an asymptotic limit, or a general real-world conclusion.

Planned Experiment 2 asks whether **evidence informativeness**, at matched evidence quantity, changes the refinement curve: repetitive experiences versus contrasting grasp/miss/slip evidence. It is not included as a completed result here. Online action selection, SFT/RL, depth/segmentation augmentation, and real-robot deployment are also not part of this completed experiment.

