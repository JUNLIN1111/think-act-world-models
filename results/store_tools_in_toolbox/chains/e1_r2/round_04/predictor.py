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
    dx=p[0]-tray[0]
    dy=p[1]-tray[1]
    a=s['heading']['toolbox']
    inside=abs(dx*math.cos(a)-dy*math.sin(a))<0.137 and abs(dy*math.cos(a)+dx*math.sin(a))<0.135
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
        previous=s['objects'][held]
        p=[pose[i]+off[i] for i in range(3)]
        s['objects'][held]=p
        p[2]=max(p[2],_support(s,held))
        v=s['velocity'][held]
        s['velocity'][held]=[0.6*(p[i]-previous[i])/dt+0.4*v[i] for i in range(3)]
        if grip>0.55:
            arm['held']=''
            if held=='wrench':
                # A wrench pinched on the handle can tip head-first during a drop.
                # Its projected center shifts toward the raised handle as it settles.
                angle=s['heading'][held]
                lever=max(0.0,off[0]*math.sin(angle)+off[1]*math.cos(angle))
                clearance=max(0.0,p[2]-_support(s,held))
                shift=min(0.012,lever*0.85,clearance*0.17)
                p[0]-=shift*math.sin(angle)
                p[1]-=shift*math.cos(angle)
    elif grip<0.45 and arm['open']>=0.45:
        axis=_rotate(pose[3:],[0.166,0,0])
        tip=[pose[i]+axis[i] for i in range(3)]
        best=1.0
        for name in s['velocity']:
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
    snapshots={0:copy.deepcopy(s)}
    if not s['started']:
        for side in s['arms']:
            s['arms'][side]['pose']=list(robot_state[side+'_ee_pose'])
            s['arms'][side]['open']=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    wanted=set(query_steps)
    for step,cmd in enumerate(actions):
        dt=cmd.get('dt_s',0.04)
        for side in s['arms']:
            _arm(s,side,cmd,dt)
        for name,v in s['velocity'].items():
            if any(a['held']==name for a in s['arms'].values()):
                continue
            p=s['objects'][name]
            for i in range(3):
                p[i]+=v[i]*dt
            p[2]-=4.905*dt*dt
            v[2]-=9.81*dt
            floor=_support(s,name)
            if p[2]<=floor:
                p[2]=floor
                v[2]=0.0
                speed=(v[0]*v[0]+v[1]*v[1])**0.5
                decay=max(0.0,1.0-3.5*dt/max(speed,1e-9))
                v[0]*=decay
                v[1]*=decay
        if step+1 in wanted:
            snapshots[step+1]=copy.deepcopy(s)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}