"""Capability-restricted evaluator of submitted multi-object predictors."""
import ast
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'state_prediction_pipeline'))
from code_runner import ALLOWED_NODES,BUILTINS,safe_import

def validate_source(source):
    if len(source)>60000:raise ValueError('Source exceeds 60000 characters')
    tree=ast.parse(source)
    for n in ast.walk(tree):
        if type(n).__name__ not in ALLOWED_NODES:raise ValueError('Unsupported syntax: '+type(n).__name__)
        if isinstance(n,ast.Attribute) and n.attr.startswith('_'):raise ValueError('Private attribute access')
        if isinstance(n,ast.Name) and n.id.startswith('__'):raise ValueError('Dunder name access')
        if isinstance(n,ast.FunctionDef) and (n.name.startswith('__') or n.decorator_list):raise ValueError('Unsupported function')
        if isinstance(n,ast.arg) and n.arg.startswith('__'):raise ValueError('Dunder argument')
        if isinstance(n,ast.Import) and any(a.name not in ('math','copy') for a in n.names):raise ValueError('Import denied')
        if isinstance(n,ast.ImportFrom) and (n.module not in ('math','copy') or n.level or any(a.name.startswith('_') for a in n.names)):raise ValueError('Import denied')
    return tree

def check_readout(x,objects):
    if not isinstance(x,dict) or set(x)!=set(objects):raise ValueError('Readout must contain exactly the requested object IDs')
    for p in x.values():
        if not isinstance(p,list) or len(p)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p):
            raise ValueError('Each position must have three finite numbers in meters')
    return x

def execute(payload):
    ns={'__builtins__':dict(BUILTINS,__import__=safe_import),'math':math,'copy':copy}
    exec(compile(validate_source(payload['code']),'<submitted_predictor>','exec'),ns)
    initial=check_readout(ns['readout'](copy.deepcopy(payload['state'])),payload['objects'])
    states=ns['predict'](copy.deepcopy(payload['state']),copy.deepcopy(payload['robot_state']),copy.deepcopy(payload['actions']),payload['query_steps'])
    if not isinstance(states,list) or len(states)!=len(payload['query_steps']):raise ValueError('Wrong number of query states')
    result={'initial_readout':initial,'readouts':[check_readout(ns['readout'](copy.deepcopy(s)),payload['objects']) for s in states]}
    if len(json.dumps(result,allow_nan=False))>250000:raise ValueError('Output too large')
    return result

def run_prediction(code,state,robot_state,actions,query_steps,objects):
    payload=dict(code=code,state=state,robot_state=robot_state,actions=actions,query_steps=query_steps,objects=objects)
    try:
        p=subprocess.run([sys.executable,'-I',__file__],input=json.dumps(payload,allow_nan=False),capture_output=True,text=True,encoding='utf-8',timeout=15)
        if p.returncode:return {'valid':False,'error':p.stderr[-1600:]}
        return {'valid':True,**json.loads(p.stdout)}
    except Exception as e:return {'valid':False,'error':type(e).__name__+': '+str(e)}

if __name__=='__main__':
    try:print(json.dumps(execute(json.load(sys.stdin)),allow_nan=False))
    except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(1)
