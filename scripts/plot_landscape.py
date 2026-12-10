"""Reproduce computation/evidence landscapes from frozen scored predictions."""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

OUT = ROOT / 'verification-output/figures'
OUT.mkdir(parents=True, exist_ok=True)
TASKS = [('store_tools_in_toolbox', 'Store tools in toolbox'), ('build_tower', 'Build tower')]
COUNTS = [1, 2, 4]
ROUNDS = list(range(9))
records = []
sources = {}
for task, _ in TASKS:
    path = ROOT / 'results' / task / 'results.json'
    sources[task] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = json.loads(path.read_text(encoding='utf-8'))
    assert len(data['rows']) == 324 and not data['unrun_or_incomplete_cells']
    rows = data['rows']
    for count in COUNTS:
        base = {(r['chain'], r['case']): r for r in rows
                if r['chain'].startswith(f'e{count}_') and r['version'] == 0 and r['status'] == 'valid'}
        for version in ROUNDS:
            cell = [r for r in rows if r['chain'].startswith(f'e{count}_') and r['version'] == version]
            assert len(cell) == 12
            valid = [r for r in cell if r['status'] == 'valid']
            paired = [r for r in valid if (r['chain'], r['case']) in base]
            records.append(dict(task=task, evidence=count, refinement=version,
                valid=len(valid), total=12,
                position_cm=float(np.mean([r['position_cm'] for r in valid])),
                moving_position_cm=float(np.mean([r['moving_position_cm'] for r in valid
                                                  if r.get('moving_position_cm') is not None])),
                paired_n=len(paired),
                delta_cm=float(np.mean([r['position_cm'] - base[r['chain'], r['case']]['position_cm']
                                       for r in paired]))))

with (OUT / 'landscape_cells.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader(); writer.writerows(records)
(OUT / 'source_hashes.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})
quality = LinearSegmentedColormap.from_list('quality', ['#16765a', '#a9ce8f', '#f4edc5', '#e49271', '#b4484d'])
change = LinearSegmentedColormap.from_list('change', ['#16765a', '#f7f5ef', '#b4484d'])

def make(metric, title, subtitle, filename, delta=False):
    values = [r[metric] for r in records]
    if delta:
        limit = max(abs(min(values)), abs(max(values)))
        limit = np.ceil(limit * 10) / 10
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        cmap = change
    else:
        vmax = np.ceil(max(values) * 2) / 2
        norm = Normalize(0, vmax)
        cmap = quality
    fig = plt.figure(figsize=(15.5, 5.9), facecolor='white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .035], left=.075, right=.95,
                          bottom=.30, top=.71, wspace=.20)
    fig.text(.075, .925, title, fontsize=23, fontweight='bold', color='#172b35')
    fig.text(.075, .866, subtitle, fontsize=11.5, color='#52616b')
    fig.text(.075, .815, 'gpt-6.2-astra  |  Codex CLI, low reasoning  |  RGB + robot states + actions  |  Object truth: evaluator only',
             fontsize=10.5, color='#52616b')
    for panel, (task, label) in enumerate(TASKS):
        ax = fig.add_subplot(gs[panel])
        lookup = {(r['evidence'], r['refinement']): r for r in records if r['task'] == task}
        matrix = np.array([[lookup[c, v][metric] for v in ROUNDS] for c in COUNTS])
        im = ax.imshow(matrix, origin='lower', aspect='auto', cmap=cmap, norm=norm,
                       interpolation='nearest')
        ax.set_title(label, loc='left', fontsize=15, pad=14, fontweight='bold')
        ax.set_xticks(ROUNDS, [str(v) for v in ROUNDS]); ax.set_yticks(range(3), COUNTS)
        ax.set_xlabel('Thinking budget: refinement rounds', labelpad=10)
        if panel == 0: ax.set_ylabel('Evidence budget: trajectories', labelpad=12)
        ax.set_xticks(np.arange(-.5, 9, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='both', length=0, pad=7)
        for spine in ax.spines.values(): spine.set_visible(False)
        for iy, c in enumerate(COUNTS):
            for ix, v in enumerate(ROUNDS):
                r = lookup[c, v]; value = r[metric]
                rgba = cmap(norm(value))
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                color = 'white' if luminance < .53 else '#17313a'
                text = f'{value:+.2f}' if delta else f'{value:.2f}'
                n = r['paired_n'] if delta else r['valid']
                ax.text(ix, iy + (.11 if n < 12 else 0), text, ha='center', va='center',
                        color=color, fontsize=11, fontweight='medium')
                if n < 12:
                    ax.text(ix, iy-.22, f'n={n}/12', ha='center', va='center', color=color, fontsize=8)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[2]))
    cb.outline.set_visible(False)
    cb.set_label('Change in error (cm)' if delta else 'Mean 3D position error (cm)', labelpad=12)
    if delta:
        notes = ['Green / negative = improved vs. initial code; red / positive = worse. Each cell is paired with version 0 on the same valid cases.',
                 'Baseline column is zero by definition. No best-checkpoint selection or smoothing. Color scale is shared across tasks.']
    else:
        notes = ['Greener = lower error. Each cell averages 3 generation repeats x 4 held-out trajectories; invalid predictions are excluded and n is shown.',
                 'Shared color scale across tasks. Different valid-case counts can affect comparisons; consult the paired-change plot.']
    notes += ['Evidence is fixed within each row; rounds add no new environment observations. Round 0 = initial code, not zero computation.',
              'Budgets count trajectories and refinement rounds, not matched tokens/time. Three repeats share the same test data.']
    for i, note in enumerate(notes): fig.text(.075, .18-i*.035, note, fontsize=9.5, color='#52616b')
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'{filename}.{suffix}', dpi=200, facecolor='white')
    plt.close(fig)

make('position_cm', 'Computation x Evidence: joint scaling landscape',
     'Held-out prediction error across all evaluated objects and future query times. Lower is better.', 'joint_landscape')
make('delta_cm', 'Does more thinking improve the world model?',
     'Paired change in held-out position error relative to each chain\'s initial code. Negative is better.', 'joint_change', delta=True)
make('moving_position_cm', 'Joint scaling landscape: moving objects only',
     'Same checkpoints; only objects that move more than 1 cm in the ground-truth trajectory. Lower is better.', 'joint_moving')
print(json.dumps({'cells': len(records), 'figures': str(OUT),
                  'flagged_cells': [r for r in records if r['valid'] < 12]}, indent=2))
