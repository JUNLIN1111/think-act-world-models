"""Frozen-evidence refinement study. Labels are read only by the score command.

The archived smoke dataset is NOT the fresh two-task primary experiment.
Native model tools are disabled; Python is an explicit restricted JSON tool.
"""
import argparse
import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial
from packets import read, write, CAMERAS
from predictor import validate_source, BUILTINS, safe_import
from contract_repair import format_contract

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'work/robodojo/joint_scaling_20261208'
ROBOT_KEYS = ['left_ee_pose', 'right_ee_pose', 'left_arm_joint_state',
              'right_arm_joint_state', 'left_ee_joint_state', 'right_ee_joint_state']
DECISION_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'properties': {'mode': {'type': 'string', 'enum': ['python', 'submit']},
                   'python_code': {'type': 'string'}, 'submission': trial.SCHEMA},
    'required': ['mode', 'python_code', 'submission']}
RULES = trial.RULES.replace(
    'There is no interactive Python tool. The harness runs submitted code only afterwards.',
    'You have an explicit Python calculation tool described below. Native tools are disabled.')
TOOL = '''
You may request up to THREE Python calculations before submitting each version.
Return mode="python", python_code defining calculate(data), and a provisional
submission with all six required fields. The next call receives the tool result.
For final submission return mode="submit", python_code="", and your full model.
calculate(data) receives {evidence: [...], provisional_submission: {...}}.
It returns a JSON-serializable result. Same Python syntax/import restrictions as
predictor; math/copy only; no print, files, network, simulator, images-as-arrays,
object labels or evaluator. You may embed your own predictor and test it with
estimated states, inspect geometry, or calculate quantities from robot readings.
Inputs encode actions by exact run-length segments [{ticks,command}]; expand to
the original list before calling predict. Native predict receives the expanded list.
Images are contact sheets: columns head/left-wrist/right-wrist, rows initial then
observed selected steps. Each tile is the ORIGINAL 640x480 image without rescaling.
Use tile-local pixel coordinates with camera intrinsics, not sheet coordinates.
All evidence is resent at every refinement. No new evidence arrives within a chain.
You may keep the previous model unchanged. Do not assume every revision must help.
Only the current version and its execution status persist; earlier drafts do not.
'''


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_hashes(hashes):
    for p, expected in hashes.items():
        if sha(p) != expected: raise ValueError('Frozen input changed: ' + p)


def evidence_order(ids, repeat):
    result = list(ids); random.Random(20261208 + repeat).shuffle(result)
    return result


def validate_split(evidence, tests):
    if len(set(evidence)) != len(evidence) or len(set(tests)) != len(tests):
        raise ValueError('Duplicate episode')
    if set(evidence) & set(tests): raise ValueError('Evidence/test overlap')


def public_frame(frame):
    return {'frame': frame['frame'], 'time_s': frame['time_s'],
            'robot_state': {k: frame['robot_state'][k] for k in ROBOT_KEYS if k in frame['robot_state']},
            'cameras': {c: {k: v for k, v in data.items() if k in
                           ['intrinsic_matrix', 'extrinsic_matrix', 'width', 'height']}
                        for c, data in frame['cameras'].items() if c in CAMERAS}}


def public_packet(packet):
    segments = []
    for a in packet['actions']:
        clean = {k: a[k] for k in ['dt_s', *ROBOT_KEYS] if k in a}
        if segments and segments[-1]['command'] == clean: segments[-1]['ticks'] += 1
        else: segments.append({'ticks': 1, 'command': clean})
    return {'task': packet['task'], 'objects': packet['objects'],
            'initial': public_frame(packet['initial']), 'action_segments': segments,
            'query_steps': packet['query_steps']}


def expand_actions(segments):
    return [copy.deepcopy(s['command']) for s in segments for _ in range(s['ticks'])]


def python_worker(payload):
    import math
    ns = {'__builtins__': dict(BUILTINS, __import__=safe_import), 'math': math, 'copy': copy}
    exec(compile(validate_source(payload['code']), '<calculation>', 'exec'), ns)
    value = ns['calculate'](copy.deepcopy(payload['data']))
    if len(json.dumps(value, allow_nan=False)) > 24000: raise ValueError('Output exceeds 24000 characters')
    return value


def python_tool(code, data):
    try:
        p = subprocess.run([sys.executable, '-I', __file__, 'worker'],
            input=json.dumps({'code': code, 'data': data}, allow_nan=False),
            capture_output=True, encoding='utf-8', timeout=12)
        if p.returncode: return {'valid': False, 'error': p.stderr[-1600:]}
        return {'valid': True, 'result': json.loads(p.stdout)}
    except Exception as e: return {'valid': False, 'error': str(e)}


def prepare_smoke():
    """Separate archived smoke fixture; never relabel as fresh primary data."""
    from PIL import Image
    folder = ROOT / 'archived_smoke'
    if (folder / 'freeze.json').exists():
        check_hashes(read(folder / 'freeze.json')); return folder
    source = BASE / 'work/robodojo/active_astra_v1/episodes'
    evidence = ['fixed_r1', 'fixed_r2', 'fixed_r3', 'fixed_r4']
    tests = ['fixed_r9', 'fixed_r10']
    validate_split(evidence, tests)
    hashes = {}
    manifest = {'task': 'store_tools_in_toolbox', 'evidence_ids': evidence, 'test_ids': tests,
                'episodes': {}, 'scope': 'archived pipeline smoke; not fresh confirmatory experiment'}
    for name in evidence + tests:
        src = source / name / 'packet'
        initial = src / 'model_initial'
        packet = public_packet(read(initial / 'packet.json'))
        paths = [initial / 'packet.json', *[initial / (c + '.jpg') for c in CAMERAS]]
        rows = [[initial / (c + '.jpg') for c in CAMERAS]]
        if name in evidence:
            fb = read(src / 'model_feedback/packet.json')
            packet['observed_frames'] = [public_frame(f) for f in fb['observed_frames']]
            packet['selected_steps'] = fb['selected_steps']
            paths.append(src / 'model_feedback/packet.json')
            for step in fb['selected_steps']:
                row = [src / 'model_feedback' / f'{step:05d}_{c}.jpg' for c in CAMERAS]
                rows.append(row); paths.extend(row)
        sheet = Image.new('RGB', (1920, 480 * len(rows)))
        for y, row in enumerate(rows):
            for x, p in enumerate(row):
                with Image.open(p) as im:
                    if im.size != (640, 480): raise ValueError('Unexpected source image dimensions')
                    sheet.paste(im, (640*x, 480*y))
        dest = folder / 'public' / name; dest.mkdir(parents=True, exist_ok=True)
        sheet.save(dest / 'views.png')
        write(dest / 'packet.json', packet)
        paths.extend([dest / 'views.png', dest / 'packet.json'])
        hashes.update({str(p): sha(p) for p in paths})
        manifest['episodes'][name] = str(dest)
    write(folder / 'manifest.json', manifest)
    # Private labels are evaluator-only and never loaded by run_chain or evaluate.
    labels = {name: str(source / name / 'packet/evaluator_only/labels.json') for name in tests}
    write(folder / 'private_labels.json', labels)
    hashes.update({p: sha(p) for p in labels.values()})
    write(folder / 'protocol.json', {
        'requested_model': 'gpt-6.2-astra', 'interface': 'Codex CLI; native tools disabled',
        'reasoning_effort': 'low', 'scope': manifest['scope'],
        'evidence_counts': [1, 2, 4], 'repeats': 3, 'max_refinements': 8,
        'python_calls_per_version_max': 3, 'llm_calls_per_version_max': 4,
        'object_truth_in_prompts': False, 'test_outcomes_in_prompts': False,
        'resume': 'Reuse exact archived calls; never silently resample errors',
        'selection': 'Last submitted candidate; invalid versions retained and counted',
        'test_state_extraction': 'Separate frozen-code visual extraction per version; cost reported separately',
        'cost': 'Actual reported tokens and wall time; rounds are secondary; image tokens may be opaque',
        'primary_pending': 'Fresh two-task collection requires reachable server',
        'horizon': '334 control steps at 25 Hz = 13.36 seconds; five query steps',
        'evidence_order_seeds': [20261208+i for i in range(3)]})
    for p in [folder/'manifest.json', folder/'protocol.json', folder/'private_labels.json']:
        hashes[str(p)] = sha(p)
    write(folder/'freeze.json', hashes)
    return folder


def call(folder, prompt, schema, images):
    if (folder/'response.json').exists():
        archived = folder/'model/calls/submit'
        request = read(archived/'request.json')
        if request['prompt'] != trial.proprio_cli.envelope(prompt, schema):
            raise ValueError('Cached call prompt differs')
        if read(archived/'schema.json') != schema: raise ValueError('Cached call schema differs')
        if [x['sha256'] for x in request['images']] != [sha(p) for p in images]:
            raise ValueError('Cached call images differ')
        trial.validate_success((archived/'events.jsonl').read_text(encoding='utf-8'),
                               (archived/'result.json').read_text(encoding='utf-8'))
        if read(folder/'response.json') != read(archived/'result.json'):
            raise ValueError('Cached response changed')
        return read(folder/'response.json')
    if folder.exists(): raise RuntimeError('Incomplete call retained; explicit transport recovery required: ' + str(folder))
    return trial.call(folder, 'astra', prompt, schema, images)


def archived_tool(path, response, data):
    digest = hashlib.sha256(json.dumps({'request': response, 'data': data}, sort_keys=True).encode()).hexdigest()
    if path.exists():
        record = read(path)
        if record.get('input_sha256') != digest: raise ValueError('Cached tool inputs differ')
        return record
    start = time.monotonic()
    record = {'request': response, 'result': python_tool(response['python_code'], data),
              'input_sha256': digest, 'seconds': time.monotonic()-start}
    write(path, record)
    return record


def finish_version(response, anchor):
    if response['mode'] != 'submit':
        return {'valid': False, 'error': 'Tool budget exhausted without final submission'}
    try:
        sub = response['submission']; state = trial.validate_submission(sub)
        return trial.predict(sub, state, dict(anchor, actions=expand_actions(anchor['action_segments'])))
    except Exception as e: return {'valid': False, 'error': str(e)}


def check_implementation(folder):
    p = folder/'implementation_freeze.json'
    if not p.exists(): raise ValueError('Seal implementation before running: use seal command')
    check_hashes(read(p))


def seal_implementation(folder):
    p = folder/'implementation_freeze.json'
    if p.exists(): check_hashes(read(p)); return
    files = [Path(__file__), Path(trial.__file__), BASE/'robodojo_worldmodel/predictor.py',
             BASE/'robodojo_worldmodel/contract_repair.py', BASE/'robodojo_worldmodel/packets.py',
             BASE/'robodojo_worldmodel/scoring.py', BASE/'state_prediction_pipeline/code_runner.py']
    files += [BASE/'robocasa_visual'/name for name in
              ['proprio_cli.py','proprio_cli_resume.py','cli_log_audit.py','physical_feedback_trial.py']]
    write(p, {str(f.resolve()): sha(f) for f in files})


def run_chain(folder, count, repeat, rounds):
    check_implementation(folder)
    check_hashes(read(folder/'freeze.json'))
    m = read(folder/'manifest.json')
    ids = evidence_order(m['evidence_ids'], repeat)[:count]
    evidence = [dict(id=i, **read(Path(m['episodes'][i])/'packet.json')) for i in ids]
    images = [Path(m['episodes'][i])/'views.png' for i in ids]
    chain = folder/'chains'/f'e{count}_r{repeat}'
    identity = {'evidence_ids': ids, 'repeat': repeat, 'count': count}
    if (chain/'identity.json').exists() and read(chain/'identity.json') != identity:
        raise ValueError('Chain identity changed')
    write(chain/'identity.json', identity)
    previous = None; status = None
    anchor = evidence[0]
    for n in range(rounds+1):
        checkpoint = chain/f'round_{n:02d}'
        if (checkpoint/'complete.json').exists():
            if read(checkpoint/'complete.json')['submission_sha256'] != sha(checkpoint/'submission.json'):
                raise ValueError('Completed submission changed')
            completion=read(checkpoint/'complete.json')
            if 'execution_sha256' in completion and completion['execution_sha256'] != sha(checkpoint/'execution.json'):
                raise ValueError('Completed execution record changed')
            previous = read(checkpoint/'submission.json'); status = read(checkpoint/'execution.json'); continue
        context = {'evidence': evidence, 'anchor_episode': ids[0], 'version': n,
                   'previous_submission': previous, 'previous_execution': status}
        history = []
        for turn in range(4):
            instruction = ('Construct an initial world model from these evidence trajectories.' if n == 0 else
                           'Reconsider the existing model using exactly the same evidence. Revise or retain it.')
            instruction += ' Initialize your submitted state for the INITIAL images of the first evidence episode.'
            if turn == 3: instruction += ' Tool budget exhausted. You must return mode="submit" now.'
            response = call(checkpoint/f'call_{turn}', RULES+'\n'+TOOL+'\n'+format_contract(anchor['objects'])+
                '\n'+instruction+'\nCONTEXT_JSON\n'+json.dumps(context)+'\nTOOL_HISTORY\n'+json.dumps(history),
                DECISION_SCHEMA, images)
            if response['mode'] == 'submit': break
            if turn == 3: break
            record = archived_tool(checkpoint/f'tool_{turn}.json', response,
                                   {'evidence': evidence, 'provisional_submission': response['submission']})
            history.append({'request': response, 'result': record['result']})
        previous = response['submission']
        status = finish_version(response, anchor)
        write(checkpoint/'submission.json', previous)
        write(checkpoint/'execution.json', status)
        (checkpoint/'predictor.py').write_text(previous['code'], encoding='utf-8')
        write(checkpoint/'complete.json', {'version': n, 'valid': status['valid'], 'tool_calls': len(history),
                                         'protocol_valid': response['mode']=='submit',
                                         'submission_sha256': sha(checkpoint/'submission.json'),
                                         'execution_sha256': sha(checkpoint/'execution.json')})
        print('VERSION_COMPLETE', count, repeat, n, 'valid=', status['valid'], flush=True)


def evaluation_gate(completion):
    if completion.get('protocol_valid') is False:
        return {'valid': False, 'error': 'Protocol-invalid version: tool budget exhausted without submission'}
    return None


def evaluate(folder, count, repeat, rounds):
    """Extraction + execution only; no test labels available in this function."""
    check_implementation(folder)
    check_hashes(read(folder/'freeze.json'))
    m = read(folder/'manifest.json')
    chain = folder/'chains'/f'e{count}_r{repeat}'
    for n in range(rounds+1):
        checkpoint = chain/f'round_{n:02d}'
        if read(checkpoint/'complete.json')['submission_sha256'] != sha(checkpoint/'submission.json'):
            raise ValueError('Completed submission changed')
        sub = read(checkpoint/'submission.json')
        for name in m['test_ids']:
            target = checkpoint/'heldout'/name
            if (target/'prediction.json').exists(): continue
            gate=evaluation_gate(read(checkpoint/'complete.json'))
            if gate is not None:
                write(target/'prediction.json',gate); continue
            public = Path(m['episodes'][name]); packet = read(public/'packet.json')
            context = {'frozen_submission': sub, 'objects': packet['objects'],
                       'initial_observation': packet['initial']}
            result = call(target/'extract', RULES+'\nExtract INITIAL state from the three initial views. '
                'Use the frozen extraction instructions. Change only reinitializable_paths; no code or '
                'parameter revisions.\nCONTEXT_JSON\n'+json.dumps(context), trial.EXTRACT_SCHEMA, [public/'views.png'])
            try:
                state = trial.validate_extraction(sub, result)
                packet['actions'] = expand_actions(packet['action_segments'])
                prediction = trial.predict(sub, state, packet)
                write(target/'state.json', state)
            except Exception as e: prediction = {'valid': False, 'error': str(e)}
            write(target/'prediction.json', prediction)
            print('PREDICTED', count, repeat, n, name, prediction['valid'], flush=True)


def score(folder):
    from scoring import score_prediction
    private = read(folder/'private_labels.json')
    rows = []
    for p in sorted((folder/'chains').glob('*/round_*/heldout/*/prediction.json')):
        checkpoint = p.parents[2]; chain = p.parents[3]
        rows.append({'chain': chain.name, 'version': int(checkpoint.name.split('_')[1]),
                     'case': p.parent.name, **score_prediction(read(p), read(private[p.parent.name]))})
    costs = {str(p.relative_to(folder)): version_cost(p) for p in (folder/'chains').glob('*/round_*')}
    incomplete=[]
    protocol=read(folder/'protocol.json')
    for count in protocol['evidence_counts']:
        for repeat in range(protocol['repeats']):
            for n in range(protocol['max_refinements']+1):
                checkpoint=folder/'chains'/f'e{count}_r{repeat}'/f'round_{n:02d}'
                for case in private:
                    if not (checkpoint/'heldout'/case/'prediction.json').exists():
                        incomplete.append({'chain': checkpoint.parent.name, 'version': n, 'case': case})
    write(folder/'results.json', {'scope': read(folder/'manifest.json')['scope'], 'rows': rows,
                                  'costs': costs, 'unrun_or_incomplete_cells': incomplete})
    print(json.dumps([dict((k, r[k]) for k in ['chain','version','case','status','position_cm','moving_position_cm'] if k in r)
                      for r in rows], indent=2))


def version_cost(checkpoint):
    def total(paths):
        result = {'calls': 0, 'attempts': 0, 'unknown_usage_attempts': 0,
                  'seconds': 0, 'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0}
        for p in paths:
            result['attempts'] += 1
            meta = read(p/'metadata.json') if (p/'metadata.json').exists() else {}
            error = read(p/'error.json') if (p/'error.json').exists() else {}
            usages = meta.get('usage', [])
            result['calls'] += len(usages)
            result['seconds'] += meta.get('seconds') or error.get('seconds') or 0
            if not usages: result['unknown_usage_attempts'] += 1
            for usage in usages:
                for k in ['input_tokens', 'cached_input_tokens', 'output_tokens']:
                    result[k] += usage.get(k, 0)
        return result
    return {'construction': total(checkpoint.glob('call_*/model/calls/submit')),
            'test_extraction': total(checkpoint.glob('heldout/*/extract/model/calls/submit')),
            'python_requests': len(list(checkpoint.glob('tool_*.json')))}


def run_grid(folder):
    check_implementation(folder)
    protocol=read(folder/'protocol.json')
    def one(count, repeat):
        run_chain(folder,count,repeat,protocol['max_refinements'])
        evaluate(folder,count,repeat,protocol['max_refinements'])
        return {'count':count,'repeat':repeat,'status':'complete'}
    statuses=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(one,c,r):(c,r) for c in protocol['evidence_counts'] for r in range(protocol['repeats'])}
        for future in as_completed(futures):
            c,r=futures[future]
            try: item=future.result()
            except Exception as e: item={'count':c,'repeat':r,'status':'interrupted','error':str(e)}
            statuses.append(item); write(folder/'grid_status.json',statuses)
            print('CHAIN_STATUS',json.dumps(item),flush=True)
    score(folder)


if __name__ == '__main__':
    if sys.argv[1:] == ['worker']:
        try: print(json.dumps(python_worker(json.load(sys.stdin)), allow_nan=False))
        except Exception as e: print(type(e).__name__+': '+str(e), file=sys.stderr); sys.exit(1)
    else:
        p=argparse.ArgumentParser(); p.add_argument('action', choices=['prepare-smoke','seal','run','evaluate','score','grid'])
        p.add_argument('--folder', type=Path, default=ROOT/'archived_smoke')
        p.add_argument('--count', type=int, choices=[1,2,4], default=1)
        p.add_argument('--repeat', type=int, choices=[0,1,2], default=0)
        p.add_argument('--rounds', type=int, default=8)
        args=p.parse_args()
        if args.action=='prepare-smoke': print(prepare_smoke())
        elif args.action=='seal': seal_implementation(args.folder)
        elif args.action=='grid': run_grid(args.folder)
        elif args.action=='run': run_chain(args.folder,args.count,args.repeat,args.rounds)
        elif args.action=='evaluate': evaluate(args.folder,args.count,args.repeat,args.rounds)
        else: score(args.folder)
