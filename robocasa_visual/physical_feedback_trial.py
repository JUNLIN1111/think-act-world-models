"""Experiment-1-only export; selected original definitions retained."""
import copy
import json
import math

SCHEMA = {'type': 'object', 'additionalProperties': False,
          'properties': {'state_description': {'type': 'string'}, 'initial_state_json': {'type': 'string'},
                         'code': {'type': 'string'}, 'state_extraction_instructions': {'type': 'string'},
                         'reinitializable_paths': {'type': 'array', 'items': {'type': 'string'}},
                         'revision_explanation': {'type': 'string'}},
          'required': ['state_description', 'initial_state_json', 'code', 'state_extraction_instructions',
                       'reinitializable_paths', 'revision_explanation']}


EXTRACT_SCHEMA = {'type': 'object', 'additionalProperties': False,
                  'properties': {'initial_state_json': {'type': 'string'}, 'observation_notes': {'type': 'string'}},
                  'required': ['initial_state_json', 'observation_notes']}


def at(obj, path):
    for k in path.split('.'):
        obj = obj[k]
    return obj


def assign(obj, path, value):
    keys = path.split('.')
    for k in keys[:-1]:
        obj = obj[k]
    obj[keys[-1]] = value


def check_shape(old, new):
    if isinstance(old, dict):
        return isinstance(new, dict) and set(old) == set(new) and all(check_shape(old[k], new[k]) for k in old)
    if isinstance(old, list):
        return isinstance(new, list) and len(old) == len(new) and all(check_shape(a, b) for a, b in zip(old, new))
    if type(old) in (float, int):
        return type(new) in (float, int) and math.isfinite(new)
    return type(new) is type(old)


def validate_submission(obj):
    if set(obj) != set(SCHEMA['required']):
        raise ValueError('Submission fields do not match')
    for k in set(obj) - {'reinitializable_paths'}:
        if not isinstance(obj[k], str):
            raise ValueError('Expected string: ' + k)
    state = json.loads(obj['initial_state_json'])
    if not isinstance(state, dict):
        raise ValueError('State must be dictionary')
    json.dumps(state, allow_nan=False)
    paths = obj['reinitializable_paths']
    if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
        raise ValueError('Provide unique reinitialization paths')
    for path in paths:
        if not isinstance(path, str) or not path or any(not k for k in path.split('.')):
            raise ValueError('Invalid state path')
        at(state, path)
        if any(other.startswith(path + '.') for other in paths):
            raise ValueError('Overlapping reinitialization paths')
    return state


def validate_extraction(sub, result):
    if set(result) != set(EXTRACT_SCHEMA['required']) or not all(isinstance(x, str) for x in result.values()):
        raise ValueError('Invalid extraction schema')
    old = json.loads(sub['initial_state_json'])
    state = json.loads(result['initial_state_json'])
    if not check_shape(old, state):
        raise ValueError('Changed state shape/type')
    expected = copy.deepcopy(old)
    for path in sub['reinitializable_paths']:
        assign(expected, path, at(state, path))
    if expected != state:
        raise ValueError('Changed frozen parameters outside reinitializable paths')
    json.dumps(state, allow_nan=False)
    return state
