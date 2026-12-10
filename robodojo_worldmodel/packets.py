"""Export explicitly separated model packets and private evaluation labels."""
import json
from pathlib import Path
import shutil

CAMERAS=['cam_head','cam_left_wrist','cam_right_wrist']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')

def public_frame(frame):
    return {k:frame[k] for k in ['frame','time_s','robot_state','cameras']}

def query_steps(n):return sorted(set([x for x in [25,75,150,300] if x<=n]+[n]))

def object_mapping(task,initial_truth):
    if task=='insert_key':
        return {'key':'key','lock':'slot'},{'key':'the metal key','lock':'the brown lock with a keyhole'}
    if task=='store_tools_in_toolbox':
        names=['hammer','pliers','tape_measure','wrench','toolbox']
        return {k:k for k in names},{k:k.replace('_',' ') for k in names}
    if task!='build_tower':raise ValueError('Task identity contract is not yet defined')
    mapping={'long_board':'block0','short_board':'block7','brown_block':'block3','green_block':'block4'}
    descriptions={'long_board':'the longer pale wooden board','short_board':'the shorter pale wooden board',
                  'brown_block':'the small brown wooden block','green_block':'the green block'}
    posts=['block1','block2','block5','block6']
    posts.sort(key=lambda k:initial_truth[k]['full_mesh_world_aabb_center_m'][0])
    for side,group in [('left',posts[:2]),('right',posts[2:])]:
        group.sort(key=lambda k:initial_truth[k]['full_mesh_world_aabb_center_m'][1],reverse=True)
        for depth,label in zip(['far','near'],group):
            key=f'white_{side}_{depth}';mapping[key]=label
            descriptions[key]=f'The white post initially on the {side}, {"farther from" if depth=="far" else "nearer to"} the robot. Identity persists after motion.'
    return mapping,descriptions

def export_case(source,dest,task,feedback):
    source,dest=Path(source),Path(dest)
    if dest.exists():raise FileExistsError(dest)
    frames=read(source/'observations/frames.json');actions=read(source/'observations/actions.json')
    truth=read(source/'evaluator_only/native_object_poses.json')
    if len(frames)!=len(actions)+1 or len(truth)!=len(frames):raise ValueError('Capture length mismatch')
    if not actions:raise ValueError('No actions')
    for i in range(len(actions)):
        if abs(frames[i+1]['time_s']-frames[i]['time_s']-0.04)>1e-5:raise ValueError('Unexpected control timing')
    mapping,descriptions=object_mapping(task,truth[0]['objects'])
    queries=query_steps(len(actions))
    selected=[]
    if feedback:
        executions=read(source/'executions.json')
        ends=[e['last_frame'] for e in executions if e.get('last_frame',0)>0]
        selected=sorted(set([ends[min(len(ends)-1,int((len(ends)-1)*q))] for q in [.25,.5,.75,1.0]]))
        queries=sorted(set(queries+selected))
    packet={'task':task,'objects':descriptions,'initial':public_frame(frames[0]),
            'actions':[dict(dt_s=0.04,**a) for a in actions],'query_steps':queries,
            'coordinate_frame':'world: x right, y away from robot, z up; meters',
            'camera_convention':'extrinsic_matrix is OpenGL camera-to-world: local x right, y up, -z forward. Flip camera y,z before applying K.'}
    write(dest/'model_initial/packet.json',packet)
    for c in CAMERAS:shutil.copyfile(source/'observations'/frames[0]['cameras'][c]['image'],dest/'model_initial'/f'{c}.jpg')
    if feedback:
        write(dest/'model_feedback/packet.json',{'observed_frames':[public_frame(frames[i]) for i in selected],
                                               'selected_steps':selected})
        for i in selected:
            for c in CAMERAS:shutil.copyfile(source/'observations'/frames[i]['cameras'][c]['image'],dest/'model_feedback'/f'{i:05d}_{c}.jpg')
    labels=[]
    for i in [0,*queries]:
        labels.append({'step':i,'time_s':frames[i]['time_s']-frames[0]['time_s'],
                       'positions':{name:truth[i]['objects'][label]['full_mesh_world_aabb_center_m'] for name,label in mapping.items()}})
    write(dest/'evaluator_only/labels.json',{'frames':labels,'identity_mapping':mapping,'source':str(source)})
    return {'task':task,'actions':len(actions),'queries':queries,'feedback':feedback}
