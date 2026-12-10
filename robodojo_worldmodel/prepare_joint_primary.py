"""Create frozen two-task manifests from the new node168 packet exports."""
import argparse
from pathlib import Path
from PIL import Image
import joint_scaling as j
from packets import read,write,CAMERAS


def prepare(source,destination):
    source,destination=Path(source),Path(destination)
    for task in ['store_tools_in_toolbox','build_tower']:
        root=destination/task
        if root.exists(): raise FileExistsError(root)
        evidence=[f'layout_{i:03d}' for i in range(13,17)]
        tests=[f'layout_{i:03d}' for i in range(17,21)]
        j.validate_split(evidence,tests)
        manifest={'task':task,'evidence_ids':evidence,'test_ids':tests,'episodes':{},
                  'scope':'Fresh two-task pilot; three generation repeats on shared data',
                  'test_action_variants':{i:('standard' if int(i[-3:])<=18 else 'shifted') for i in tests}}
        hashes={};labels={};horizons=set();queries={}
        for name in evidence+tests:
            src=source/task/name; initial=src/'model_initial'
            original=read(initial/'packet.json'); packet=j.public_packet(original)
            horizons.add(len(original['actions']));queries[name]=packet['query_steps']
            files=[initial/'packet.json',*[initial/(c+'.jpg') for c in CAMERAS]]
            rows=[[initial/(c+'.jpg') for c in CAMERAS]]
            if name in evidence:
                observed=read(src/'model_feedback/packet.json')
                if len(observed['selected_steps'])!=4: raise ValueError('Require four feedback frames')
                packet.update(observed_frames=[j.public_frame(f) for f in observed['observed_frames']],
                              selected_steps=observed['selected_steps'])
                files.append(src/'model_feedback/packet.json')
                for step in observed['selected_steps']:
                    row=[src/'model_feedback'/f'{step:05d}_{c}.jpg' for c in CAMERAS]
                    rows.append(row);files.extend(row)
            else:
                if (src/'model_feedback').exists(): raise ValueError('Test packet must not supply outcomes')
                labels[name]=str((src/'evaluator_only/labels.json').resolve())
            sheet=Image.new('RGB',(1920,480*len(rows)))
            for y,row in enumerate(rows):
                for x,p in enumerate(row):
                    with Image.open(p) as im:
                        if im.size!=(640,480):raise ValueError('Unexpected image shape')
                        sheet.paste(im,(x*640,y*480))
            public=root/'public'/name;public.mkdir(parents=True)
            sheet.save(public/'views.png');write(public/'packet.json',packet)
            files.extend([public/'views.png',public/'packet.json'])
            hashes.update({str(p.resolve()):j.sha(p) for p in files})
            manifest['episodes'][name]=str(public.resolve())
        if len(horizons)!=1:raise ValueError('Horizon differs within task')
        protocol={'task':task,'requested_model':'gpt-6.2-astra','interface':'Codex CLI; native tools disabled',
                  'reasoning_effort':'low','scope':manifest['scope'],'evidence_counts':[1,2,4],
                  'repeats':3,'max_refinements':8,'python_calls_per_version_max':3,'llm_calls_per_version_max':4,
                  'object_truth_in_prompts':False,'test_outcomes_in_prompts':False,
                  'horizon_steps':next(iter(horizons)),'dt_s':.04,'query_steps_by_episode':queries,
                  'test_count':4,'test_extraction_cost':'separate from model construction/refinement',
                  'metrics':['mean 3D Euclidean position error cm','moving-object position error cm',
                             'initial error cm','displacement error cm','stationary baseline cm'],
                  'invalid_outputs':'retain and report; no operator physics repair',
                  'retention':'last submitted candidate; all versions saved',
                  'repeats_are':'Independent model generations; not independent environment datasets'}
        write(root/'manifest.json',manifest);write(root/'private_labels.json',labels);write(root/'protocol.json',protocol)
        for p in [root/'manifest.json',root/'private_labels.json',root/'protocol.json',Path(__file__)]:
            hashes[str(p.resolve())]=j.sha(p)
        hashes.update({p:j.sha(p) for p in labels.values()})
        write(root/'freeze.json',hashes);j.seal_implementation(root)
        print('FROZEN',task,'evidence=4 tests=4 horizon=',next(iter(horizons)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();prepare(a.source,a.destination)
