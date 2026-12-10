import math
import copy

def _cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]

def _rotate(q,v,inverse=False):
    norm=max(1e-9,sum(x*x for x in q)**0.5)
    w=q[0]/norm
    axis=[x*(-1 if inverse else 1)/norm for x in q[1:]]
    c=_cross(axis,v)
    d=_cross(axis,c)
    return [v[i]+2*(w*c[i]+d[i]) for i in range(3)]

def _support(s,name):
    h={'wrench':0.008,'hammer':0.016,'pliers':0.012,'tape_measure':0.019}[name]
    p=s['objects'][name]
    tray=s['objects']['toolbox']
    inside=abs(p[0]-tray[0])<0.137 and abs(p[1]-tray[1])<0.135
    return s['table']+h+(0.022 if inside else 0.0)

def _arm(s,side,cmd,dt):
    arm=s['arms'][side]
    old=arm['pose']
    target=cmd.get(side+'_ee_pose',old)
    delta=[target[i]-old[i] for i in range(3)]
    fraction=min(0.92,1.4*dt/max(1e-9,sum(x*x for x in delta)**0.5))
    pose=[old[i]+fraction*delta[i] for i in range(3)]+list(target[3:])
    arm['pose']=pose
    grip=cmd[side+'_ee_joint_state'][0]
    held=arm['held']
    if held:
        off=_rotate(pose[3:],arm['offset'])
        p=s['objects'][held]
        previous=p[2]
        for i in range(3):
            p[i]=pose[i]+off[i]
        p[2]=max(p[2],_support(s,held))
        s['vz'][held]=(p[2]-previous)/dt
        if grip>0.55:
            arm['held']=''
    elif grip<0.45 and arm['open']>=0.45:
        axis=_rotate(pose[3:],[0.166,0,0])
        tip=[pose[i]+axis[i] for i in range(3)]
        best=1.0
        for name in s['vz']:
            if any(a['held']==name for a in s['arms'].values()):
                continue
            p=s['objects'][name]
            dx=tip[0]-p[0]
            dy=tip[1]-p[1]
            angle=s['heading'][name]
            across=dx*math.cos(angle)-dy*math.sin(angle)
            along=dx*math.sin(angle)+dy*math.cos(angle)
            length={'wrench':0.088,'hammer':0.105,'pliers':0.075,'tape_measure':0.029}[name]
            score=(across/0.025)**2+(along/length)**4+((tip[2]-p[2])/0.031)**2
            if score<best:
                best=score
                arm['held']=name
                arm['offset']=_rotate(pose[3:],[p[i]-pose[i] for i in range(3)],True)
    arm['open']=grip

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in s['arms']:
            s['arms'][side]['pose']=list(robot_state[side+'_ee_pose'])
            s['arms'][side]['open']=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    snapshots={0:copy.deepcopy(s)}
    wanted=set(query_steps)
    for step,cmd in enumerate(actions):
        dt=cmd.get('dt_s',0.04)
        for side in s['arms']:
            _arm(s,side,cmd,dt)
        for name in s['vz']:
            if any(a['held']==name for a in s['arms'].values()):
                continue
            p=s['objects'][name]
            floor=_support(s,name)
            p[2]+=dt*s['vz'][name]-4.905*dt*dt
            s['vz'][name]-=9.81*dt
            if p[2]<=floor:
                p[2]=floor
                s['vz'][name]=0.0
        if step+1 in wanted:
            snapshots[step+1]=copy.deepcopy(s)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}