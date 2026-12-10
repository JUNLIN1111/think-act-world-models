import math
import copy

_HEIGHT={'wrench':0.007,'hammer':0.014,'pliers':0.009,'tape_measure':0.020}
_LENGTH={'wrench':0.095,'hammer':0.13,'pliers':0.083,'tape_measure':0.031}
_WIDTH={'wrench':0.028,'hammer':0.028,'pliers':0.035,'tape_measure':0.032}

def _tip(pose):
    w,x,y,z=pose[3:7]
    axis=[1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]
    return [pose[i]+0.158*axis[i] for i in range(3)]

def _joint_point(j):
    a,b,c,d,e,f=j
    radius=0.245*math.sin(b)+0.235*math.cos(b-c)+0.065*math.cos(b-c+d)
    height=0.245*math.cos(b)-0.235*math.sin(b-c)-0.065*math.sin(b-c+d)
    return [-radius*math.sin(a),radius*math.cos(a),height]

def _advance(s,robot,cmd,side):
    h=s['hands'][side]
    old=h['pose']
    if side+'_ee_pose' in cmd:
        goal=cmd[side+'_ee_pose']
    else:
        anchor=robot[side+'_ee_pose']
        start=_joint_point(robot[side+'_arm_joint_state'])
        end=_joint_point(cmd[side+'_arm_joint_state'])
        goal=[anchor[i]+end[i]-start[i] for i in range(3)]+list(anchor[3:7])
    distance=sum((goal[i]-old[i])**2 for i in range(3))**0.5
    gain=min(0.89,0.055/max(distance,0.000001))
    pose=[old[i]+gain*(goal[i]-old[i]) for i in range(3)]+list(goal[3:7])
    tip=_tip(pose)
    last=_tip(old)
    delta=[tip[i]-last[i] for i in range(3)]
    g=cmd[side+'_ee_joint_state'][0]
    held=h['held']
    if held:
        h['travel']+=(delta[0]**2+delta[1]**2)**0.5
        if g>0.5 or h['travel']>h['limit']:
            h['held']=''
        else:
            p=s['objects'][held]
            for i in range(3):
                p[i]+=delta[i]
            p[2]=max(p[2],s['table']+_HEIGHT[held])
    elif g<0.45 and h['opening']>=0.45:
        best=1.0
        for name in _HEIGHT:
            if any(other['held']==name for other in s['hands'].values()):
                continue
            p=s['objects'][name]
            dx,dy=tip[0]-p[0],tip[1]-p[1]
            a=s['heading'][name]
            cross=dx*math.cos(a)-dy*math.sin(a)
            along=dx*math.sin(a)+dy*math.cos(a)
            score=max(abs(cross)/_WIDTH[name],abs(along)/_LENGTH[name],abs(tip[2]-p[2])/0.025)
            if score<best:
                best=score
                h['held']=name
                h['travel']=0.0
                h['limit']=max(0.017,0.28-5.7*max(0.0,along+0.08)) if name=='wrench' else 2.0
    h['opening']=g
    h['pose']=pose

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    saved={0:copy.deepcopy(s)}
    wanted=set(query_steps)
    if not s['started']:
        for side,h in s['hands'].items():
            h['pose']=list(robot_state[side+'_ee_pose'])
            h['opening']=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    for k,cmd in enumerate(actions):
        for side in ('left','right'):
            _advance(s,robot_state,cmd,side)
        box=s['objects']['toolbox']
        dt=cmd.get('dt_s',0.04)
        for name in _HEIGHT:
            if any(h['held']==name for h in s['hands'].values()):
                s['vz'][name]=0.0
                continue
            p=s['objects'][name]
            ground=s['table']+_HEIGHT[name]
            if abs(p[0]-box[0])<0.14 and abs(p[1]-box[1])<0.13:
                ground+=0.018
            s['vz'][name]-=9.81*dt
            p[2]+=s['vz'][name]*dt
            if p[2]<=ground:
                p[2]=ground
                s['vz'][name]=0.0
        if k+1 in wanted:
            saved[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(saved[k]) for k in query_steps]

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}