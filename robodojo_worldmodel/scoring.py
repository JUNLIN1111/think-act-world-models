"""Numerical scorer, never imported by model-facing prompting stages."""
import argparse
import html
import math
from pathlib import Path
from packets import read,write

def dist(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))*100
def mean(x):return sum(x)/len(x) if x else None

def score_prediction(p,truth):
    if not p.get('valid'):return {'status':'invalid','error':p.get('error')}
    initial=truth['frames'][0]['positions'];actual=truth['frames'][1:]
    if len(actual)!=len(p['readouts']):raise ValueError('Prediction/truth length mismatch')
    moving={k for k in initial if max(dist(f['positions'][k],initial[k]) for f in actual)>1}
    rows=[]
    for i,(pred,frame) in enumerate(zip(p['readouts'],actual)):
        for name,true in frame['positions'].items():
            observed_initial=p['initial_readout'][name]
            dp=[a-b for a,b in zip(pred[name],observed_initial)]
            dt=[a-b for a,b in zip(true,initial[name])]
            rows.append({'object':name,'query':i,'time_s':frame.get('time_s'),'position_cm':dist(pred[name],true),
              'displacement_cm':dist(dp,dt),'estimated_stationary_cm':dist(observed_initial,true),
              'oracle_stationary_cm':dist(initial[name],true),'moving':name in moving})
    return {'status':'valid','position_cm':mean([r['position_cm'] for r in rows]),
       'initial_cm':mean([dist(p['initial_readout'][k],v) for k,v in initial.items()]),
       'displacement_cm':mean([r['displacement_cm'] for r in rows]),
       'moving_position_cm':mean([r['position_cm'] for r in rows if r['moving']]),
       'estimated_stationary_cm':mean([r['estimated_stationary_cm'] for r in rows]),
       'oracle_stationary_cm':mean([r['oracle_stationary_cm'] for r in rows]),'rows':rows}

def report(root):
    root=Path(root);protocol=read(root/'protocol.json');rows=[];details={}
    for model,meta in protocol['models'].items():
        scores={}
        for case in ['test_01','test_02']:
            truth=read(root/'cases'/case/'evaluator_only/labels.json')
            for stage in ['before','after']:
                folder=root/'chains'/model/'heldout'/case/stage;p=folder/'prediction.json'
                if p.exists():scores[case,stage]=score_prediction(read(p),truth)
                else:
                    err=read(folder/'completion.json') if (folder/'completion.json').exists() else read(root/'chains'/model/'completion.json') if (root/'chains'/model/'completion.json').exists() else {'error':'not finished'}
                    scores[case,stage]={'status':'missing','error':err}
        paired=[c for c in ['test_01','test_02'] if all(scores[c,s]['status']=='valid' for s in ['before','after'])]
        row={'model':meta['requested_model'],'transport':meta['transport'],'paired_cases':len(paired)}
        for stage in ['before','after']:
            valid=[scores[c,stage] for c in ['test_01','test_02'] if scores[c,stage]['status']=='valid']
            row[stage+'_valid_cases']=len(valid)
            row[stage+'_all_valid_position_cm']=mean([x['position_cm'] for x in valid])
            for metric in ['position_cm','initial_cm','displacement_cm','moving_position_cm','estimated_stationary_cm','oracle_stationary_cm']:
                vals=[scores[c,stage][metric] for c in paired if scores[c,stage][metric] is not None]
                row[stage+'_'+metric]=mean(vals)
        rows.append(row);details[model]={c+'_'+s:v for (c,s),v in scores.items()}
    write(root/'report/results.json',{'task':protocol['task'],'rows':rows,'details':details})
    def val(x):return '—' if x is None else f'{x:.2f}'
    def pair(row,k):return val(row['before_'+k])+' → '+val(row['after_'+k])
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in [r['model'],r['transport'],str(r['paired_cases'])+'/2',pair(r,'position_cm'),pair(r,'initial_cm'),pair(r,'displacement_cm'),pair(r,'moving_position_cm'),pair(r,'estimated_stationary_cm')])+'</tr>' for r in rows)
    doc='''<!doctype html><meta charset="utf-8"><style>body{font:16px Arial;max-width:1450px;margin:40px auto;color:#172033}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccd3df;padding:12px;text-align:left}th{background:#eef2f7}p{line-height:1.6}small{color:#536176}</style>'''
    doc+=f'<h1>RoboDojo: {html.escape(protocol["task"])}</h1><p>One visual-feedback revision. Before → After. New layouts only; no test outcomes fed back.</p>'
    doc+='<table><tr>'+''.join('<th>'+x+'</th>' for x in ['Requested model ID','Interface','Paired layouts','Position error (cm)','Initial-state error (cm)','Motion error (cm)','Moving-object error (cm)','Keep estimated position baseline (cm)'])+'</tr>'+table+'</table>'
    doc+='<p>Errors are mean 3D Euclidean distances, not pixel errors or official robot task success. Paired means use layouts valid in both conditions. Invalid generations and API failures are not zero-error cases; details are in results.json. “Moving” means displacement exceeds 1 cm at a scored instant. One chain per task/model and two held-out layouts are exploratory, not statistically conclusive.</p><p>Models receive RGB, robot proprioception, calibration and commands. Feedback includes images and robot readings, never numerical external-object truth. CLI/API results have different system context and compute and should not be treated as a perfectly controlled provider ranking.</p>'
    doc+='<p><b>Available results, including unpaired conditions</b></p><table><tr><th>Requested model ID</th><th>Valid Before / After</th><th>Available position error (cm), Before → After</th></tr>'
    for row in rows:
        doc+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [row['model'],f"{row['before_valid_cases']}/2 / {row['after_valid_cases']}/2",val(row['before_all_valid_position_cm'])+' → '+val(row['after_all_valid_position_cm'])])+'</tr>'
    doc+='</table><p>Unpaired values use each condition’s available cases and must not be treated as a controlled before/after improvement. Original stationary trajectories are retained, per the user’s instruction.</p>'
    (root/'report/REPORT.html').write_text(doc,encoding='utf-8')
    print(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');args=p.parse_args();report(args.root)
