import math
import copy

_HEIGHT={'hammer':0.012,'wrench':0.006,'pliers':0.007,'tape_measure':0.014}
_LENGTH={'hammer':0.115,'wrench':0.087,'pliers':0.080,'tape_measure':0.022}

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}

def _axis(p):
    w,x,y,z=p[3:7]
    return [1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]

def _tip(p):
    return [p[i]+0.15*a for i,a in enumerate(_axis(p))]

def _joint_point(j):
    a,b,c,d,e,f=j
    r=0.27*math.sin(b)+0.25*math.sin(b-c)+0.09*math.cos(b-c+d)
    h=0.27*math.cos(b)-0.25*math.cos(b-c)-0.09*math.sin(b-c+d)
    return [-r*math.sin(a),r*math.cos(a),h]

def _advance(s,side,cmd,robot,dt):
    hand=s['hands'][side]
    prev=hand['pose']
    target=cmd.get(side+'_ee_pose')
    if target is None:
        origin=robot[side+'_ee_pose']
        base=_joint_point(robot[side+'_arm_joint_state'])
        end=_joint_point(cmd[side+'_arm_joint_state'])
        target=[origin[i]+end[i]-base[i] for i in range(3)]+list(origin[3:])
    distance=sum((target[i]-prev[i])**2 for i in range(3))**0.5
    gain=min(0.96,dt*1.5/max(distance,0.00001))
    pose=[prev[i]+gain*(target[i]-prev[i]) for i in range(3)]
    sign=1 if sum(prev[i]*target[i] for i in range(3,7))>=0 else -1
    q=[prev[i]*(1-gain)+gain*sign*target[i] for i in range(3,7)]
    n=sum(v*v for v in q)**0.5
    pose.extend([v/n for v in q])
    oldtip=_tip(prev)
    tip=_tip(pose)
    change=[a-b for a,b in zip(tip,oldtip)]
    opening=cmd[side+'_ee_joint_state']
    if isinstance(opening,(list,tuple)):
        opening=opening[0]
    held=hand['held']
    if held:
        p=s['objects'][held]
        for i in range(3):
            p[i]+=change[i]
        hand['lift']+=max(0.0,change[2])
        s['vz'][held]=change[2]/dt
        if opening>0.55 or (held=='pliers' and hand['lift']>0.036):
            hand['held']=''
            if held=='pliers' and opening<0.55:
                p[1]-=0.035
                s['yaw'][held]+=0.5
    elif opening<0.4 and hand['open']>=0.4:
        best=1.0
        choice=''
        for name in _HEIGHT:
            if any(h['held']==name for h in s['hands'].values()):
                continue
            p=s['objects'][name]
            dx,dy=tip[0]-p[0],tip[1]-p[1]
            yaw=s['yaw'][name]
            along=dx*math.sin(yaw)+dy*math.cos(yaw)
            across=dx*math.cos(yaw)-dy*math.sin(yaw)
            score=(across/0.029)**2+(along/_LENGTH[name])**4+((tip[2]-p[2])/0.031)**2
            if score<best:
                best,choice=score,name
        hand['held']=choice
        hand['lift']=0.0
    hand['pose']=pose
    hand['open']=opening

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in s['hands']:
            h=s['hands'][side]
            h['pose']=list(robot_state[side+'_ee_pose'])
            g=robot_state[side+'_ee_joint_state']
            h['open']=g[0] if isinstance(g,(list,tuple)) else g
        s['started']=True
    wanted=set(query_steps)
    snapshots={0:copy.deepcopy(s)}
    for tick,cmd in enumerate(actions):
        dt=cmd.get('dt_s',0.04)
        for side in s['hands']:
            _advance(s,side,cmd,robot_state,dt)
        box=s['objects']['toolbox']
        for name in _HEIGHT:
            if any(h['held']==name for h in s['hands'].values()):
                continue
            p=s['objects'][name]
            floor=s['table']+_HEIGHT[name]
            if abs(p[0]-box[0])<0.142 and abs(p[1]-box[1])<0.125:
                floor+=0.021
            s['vz'][name]-=9.81*dt
            p[2]+=s['vz'][name]*dt
            if p[2]<=floor:
                p[2]=floor
                s['vz'][name]=0.0
        if tick+1 in wanted:
            snapshots[tick+1]=copy.deepcopy(s)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]