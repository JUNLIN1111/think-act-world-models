"""Experiment-1-only export; selected original definitions retained."""
import json

def shape_issue(old,new,path='state'):
    if isinstance(old,dict):
        if not isinstance(new,dict):return f'{path}: expected dictionary'
        if set(old)!=set(new):return f'{path}: missing keys {sorted(set(old)-set(new))}; extra keys {sorted(set(new)-set(old))}'
        for k in old:
            error=shape_issue(old[k],new[k],path+'.'+k)
            if error:return error
    elif isinstance(old,list):
        if not isinstance(new,list):return f'{path}: expected array'
        if len(old)!=len(new):return f'{path}: expected array length {len(old)}, got {len(new)}'
        for i,(a,b) in enumerate(zip(old,new)):
            error=shape_issue(a,b,f'{path}[{i}]')
            if error:return error
    elif type(old) in (int,float):
        if type(new) not in (int,float):return f'{path}: expected finite number'
    elif type(old)!=type(new):return f'{path}: expected {type(old).__name__}'
    return ''


def format_contract(objects):
    return '''MANDATORY SUBMISSION CONTRACT, EXPLICIT CHECKLIST:
Return ONE JSON object, never [] or a list. Use EXACTLY these six top-level keys:
state_description (string), initial_state_json (string encoding a JSON dictionary),
code (string), state_extraction_instructions (string), reinitializable_paths (array
of existing dot-separated dictionary paths), revision_explanation (string).
No extra type or state_description_repeat fields. No Markdown code fences.
Your code MUST define predict(state, robot_state, actions, query_steps) returning
one state per requested step, and readout(state) returning a DICTIONARY with
EXACTLY these object IDs: '''+json.dumps(list(objects))+'''.
Every ID must appear even when static or stored outside state['objects'].
Each readout value must be a list of three finite world coordinates in meters.
Use your own estimated values, not dummy values or an example schema.
readout must work on BOTH your initial state and every predicted state.
Dictionary objects use string IDs, not numeric indexes. Match your own state
structure consistently. Every reinitializable_path must exist in your state;
do not list nonexistent fingers or other keys. Preserve each array length/type
when extracting new initial states. Use named functions rather than lambda.
Check Python brackets and indentation. Only math/copy imports are allowed.
This clarification contains NO physical ground truth or numerical score.
'''
