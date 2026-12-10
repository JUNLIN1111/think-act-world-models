# Release and reproduction notes

This is a curated export of the completed 2026-12-08 experiment, packaged on 2026-12-10. The original frozen experiment remains unchanged.

## What was retained

- All 162 submitted state descriptions, extraction instructions, predictors, and completion records.
- All 648 held-out predictions, including 9 invalid results; the 639 valid extracted states.
- The 16 exported observation packets, including images and evaluator-only numerical labels.
- Original score files, protocols, completed-chain status, figures, and aggregate cost records.
- Original experiment loop, split/preparation logic, scorer, restricted executor, and focused tests.

`provenance/export_manifest.json` maps exported artifacts to relative original source names and SHA-256 hashes. It does not include the workstation username or server addresses. `python scripts/verify_results.py` checks all exported artifact hashes. Evaluator label files omit their original `source` deployment-path metadata; their frames and identity mappings are unchanged, and both original and exported hashes are recorded.

## Packaging-only adaptations

The historical implementation imported modules from earlier RoboCasa experiments. The release keeps those module names for compatibility but exports only the definitions needed by Experiment 1. The prompt, submission schema, extraction validation, and CLI call implementation are retained. The unused direct-provider API branch now raises an explicit error rather than requiring provider credentials. The plot script reads `results/` and writes regenerated plots to `verification-output/figures/` inside this repository, preserving archived figures.

No saved generated predictor, state, prediction, or score is repaired or normalized. New experiments generate their own local manifests and hashes through `prepare_joint_primary.py`; original machine-specific freeze files are not falsely presented as portable manifests.

## Simulation and data provenance

The two tasks were captured in RoboDojo using Isaac Sim 5.1 at 25 Hz. The release contains exported observation packets, not a standalone replacement for RoboDojo/Isaac Sim or their assets. Images are simulator renderings; numerical labels are extracted privately for evaluation. Object targets are full-mesh world-AABB centers.

Reproducing the **recorded-data experiment** requires Python and, for fresh generations, the model interface. Recollecting physics trajectories requires a separately configured compatible RoboDojo/Isaac Sim installation and its asset permissions. No license to third-party assets or simulator software is conveyed by this repository. A separate redistribution/open-source license has not been selected for this research snapshot.

## Isolation and audit limits

The prompting code uses allowlisted public fields. Evaluator labels are supplied in the repository for reproducibility, but are never included in model prompts. Native CLI tools are disabled and event auditing rejects native tool activity. The custom Python calculator accepts JSON evidence and permits only math/copy imports and restricted builtins; it has a timeout and output limit. This is not a general hostile-code security boundary.

Raw CLI event/reasoning logs, authentication material, internal host paths, one-off recovery scripts, and deployment-specific launch scripts are omitted. Aggregate cost records are retained. Therefore this export supports exact scoring/code replay and a fresh execution of the experimental procedure, but not a full reconstruction of the CLI's hidden context or unavailable model checkpoint.

The recorded future motion is deterministic for each saved episode. Repeated initial-state extraction is stochastic model output. These are different sources of variation.
