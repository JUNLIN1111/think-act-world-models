"""Verify copied artifacts and replay saved evaluations without model calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'robodojo_worldmodel'))
from scoring import score_prediction
from predictor import run_prediction


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def equal(a, b, where='root'):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            equal(a[k], b[k], where + '.' + k)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, where + f'[{i}]')
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), (where, a, b)
    else:
        assert a == b, (where, a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Also execute all valid saved predictors (no LLM calls).')
    args = parser.parse_args()
    manifest = read(ROOT / 'provenance/export_manifest.json')
    for entry in manifest['files']:
        p = ROOT / entry['release']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == entry['sha256'], f'Changed artifact: {p}'
    totals = {'evaluations': 0, 'valid': 0, 'invalid': 0, 'executed': 0}
    for task in ['store_tools_in_toolbox', 'build_tower']:
        result_root = ROOT / 'results' / task
        result = read(result_root / 'results.json')
        assert len(result['rows']) == 324 and not result['unrun_or_incomplete_cells']
        assert len(list((result_root / 'chains').glob('*/round_*/submission.json'))) == 81
        for row in result['rows']:
            version = result_root / 'chains' / row['chain'] / f"round_{row['version']:02d}"
            case = version / 'heldout' / row['case']
            prediction = read(case / 'prediction.json')
            packet_root = ROOT / 'data/packets' / task / row['case']
            truth = read(packet_root / 'evaluator_only/labels.json')
            score = score_prediction(prediction, truth)
            expected = {k: v for k, v in row.items() if k not in ('chain', 'version', 'case')}
            equal(score, expected, f"{task}/{row['chain']}/{row['version']}/{row['case']}")
            totals['evaluations'] += 1
            totals[score['status']] += 1
            if args.execute and prediction['valid']:
                packet = read(packet_root / 'model_initial/packet.json')
                replay = run_prediction((version / 'predictor.py').read_text(encoding='utf-8'),
                    read(case / 'state.json'), packet['initial']['robot_state'],
                    packet['actions'], packet['query_steps'], list(packet['objects']))
                equal(replay, prediction, str(case))
                totals['executed'] += 1
        print(f'{task}: 324 archived evaluations verified', flush=True)
    assert totals['valid'] == 639 and totals['invalid'] == 9
    print(json.dumps({'artifact_hashes_checked': len(manifest['files']), **totals}, indent=2))


if __name__ == '__main__':
    main()
