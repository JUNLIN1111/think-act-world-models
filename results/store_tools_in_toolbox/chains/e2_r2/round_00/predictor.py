import math
import copy

HALF_HEIGHT = {'hammer':0.018,'pliers':0.011,'wrench':0.009,'tape_measure':0.018}
HALF_LENGTH = {'hammer':0.112,'pliers':0.08,'wrench':0.088,'tape_measure':0.03}

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}

def _tip(p):
    w,x,y,z=p[3:7]
    return [p[0]+0.174*(1-2*(y*y+z*z)),p[1]+0.348*(x*y+w*z),p[2]+0.348*(x*z-w*y)]

def _coordinates(state,name,x,y):
    p=state['objects'][name]
    a=state['heading'][name]
    dx=x-p[0]
    dy=y-p[1]
    return dx*math.cos(a)-dy*math.sin(a), dx*math.sin(a)+dy*math.cos(a)

def _grasp(state,side,tip):
    best=''
    score=1.0
    for name in HALF_HEIGHT:
        p=state['objects'][name]
        if state['owner'][name] or abs(tip[2]-p[2])>0.031:
            continue
        cross,along=_coordinates(state,name,tip[0],tip[1])
        width=0.029 if name=='tape_measure' else 0.037
        value=(cross/width)**2+(along/(HALF_LENGTH[name]+0.004))**4
        if value<score:
            best=name
            score=value
    if best:
        state['owner'][best]=side
        state['vz'][best]=0.0

def _joint_target(state,side,action,robot):
    q=action[side+'_arm_joint_state']
    home=robot[side+'_ee_pose']
    def reach(j):
        radial=0.26*math.sin(j[1])+0.23*math.sin(j[1]-j[2])+0.09*math.cos(j[1]-j[2]+j[3])
        return [-radial*math.sin(j[0]),radial*math.cos(j[0]),0.26*math.cos(j[1])-0.23*math.cos(j[1]-j[2])+0.09*math.sin(j[1]-j[2]+j[3])]
    r=reach(q)
    b=reach(robot[side+'_arm_joint_state'])
    return [home[i]+r[i]-b[i] for i in range(3)]+list(home[3:7])

def _arm(state,side,action,robot,dt):
    old=state['arms'][side]
    key=side+'_ee_pose'
    target=action[key] if key in action else _joint_target(state,side,action,robot)
    delta=[target[i]-old[i] for i in range(3)]
    scale=min(0.96,0.95*dt/max(0.000001,sum(d*d for d in delta)**0.5))
    p=[old[i]+scale*delta[i] for i in range(3)]+list(target[3:7])
    state['arms'][side]=p
    prev=_tip(old)
    tip=_tip(p)
    opening=action[side+'_ee_joint_state'][0]
    for name in HALF_HEIGHT:
        if state['owner'][name]!=side:
            continue
        pos=state['objects'][name]
        if opening>0.55:
            state['owner'][name]=''
            continue
        dx=tip[0]-prev[0]
        dy=tip[1]-prev[1]
        # A suspended long tool can strike another tool as it passes over it.
        blocked=False
        for other in HALF_HEIGHT:
            if other==name or state['owner'][other]:
                continue
            c,l=_coordinates(state,other,pos[0]+dx,pos[1]+dy)
            if abs(c)<0.029 and abs(l)<HALF_LENGTH[name]+HALF_LENGTH[other] and pos[2]<state['objects'][other][2]+0.055 and abs(dx)>0.002:
                blocked=True
        if blocked:
            state['owner'][name]=''
        else:
            for i in range(3):
                pos[i]+=tip[i]-prev[i]
            state['vz'][name]=(tip[2]-prev[2])/dt
    if opening<0.45 and state['opening'][side]>=0.45:
        _grasp(state,side,tip)
    state['opening'][side]=opening

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    out={0:copy.deepcopy(s)}
    wanted=set(query_steps)
    if not s['started']:
        for side in ('left','right'):
            s['arms'][side]=list(robot_state[side+'_ee_pose'])
            s['opening'][side]=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    for k,action in enumerate(actions):
        dt=action.get('dt_s',0.04)
        for side in ('left','right'):
            _arm(s,side,action,robot_state,dt)
        box=s['objects']['toolbox']
        for name in HALF_HEIGHT:
            if s['owner'][name]:
                continue
            p=s['objects'][name]
            floor=s['table']+HALF_HEIGHT[name]
            if abs(p[0]-box[0])<0.14 and abs(p[1]-box[1])<0.13:
                floor+=0.025
            s['vz'][name]-=9.81*dt
            p[2]+=dt*s['vz'][name]
            if p[2]<=floor:
                p[2]=floor
                s['vz'][name]=0.0
        if k+1 in wanted:
            out[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(out[k]) for k in query_steps]