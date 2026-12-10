import math
import copy

HALF_HEIGHT = {'hammer': 0.017, 'pliers': 0.009, 'wrench': 0.008, 'tape_measure': 0.021}
GRASP_LENGTH = {'hammer': 0.110, 'pliers': 0.077, 'wrench': 0.092, 'tape_measure': 0.030}

def _rotate(q, v):
    w,x,y,z = q
    a,b,c = v
    u = 2*(y*c-z*b)
    t = 2*(z*a-x*c)
    s = 2*(x*b-y*a)
    return [a+w*u+y*s-z*t, b+w*t+z*u-x*s, c+w*s+x*t-y*u]

def _joint_offset(joints):
    a,b,c,d,e,f = joints
    reach = 0.11 + 0.28*math.sin(b) + 0.23*(math.cos(b-c)-1) + 0.08*(math.cos(b-c+d)-1)
    return [-math.sin(a)*reach, math.cos(a)*reach-0.11, 0.28*(math.cos(b)-1)+0.23*math.sin(b-c)-0.08*math.sin(b-c+d)]

def _target(action, side, robot):
    key = side+'_ee_pose'
    if key in action:
        return action[key]
    base = robot[key]
    joint_key = side+'_arm_joint_state'
    start = _joint_offset(robot[joint_key])
    end = _joint_offset(action[joint_key])
    return [base[i]+end[i]-start[i] for i in range(3)] + list(base[3:])

def _track(old, target, dt):
    distance = sum((a-b)**2 for a,b in zip(old[:3], target[:3]))**0.5
    gain = min(0.90, dt*0.85/max(0.00001,distance))
    pos = [old[i]+gain*(target[i]-old[i]) for i in range(3)]
    sign = 1 if sum(old[i]*target[i] for i in range(3,7)) >= 0 else -1
    q = [0.25*old[i]+0.75*sign*target[i] for i in range(3,7)]
    norm = sum(a*a for a in q)**0.5
    return pos + [a/norm for a in q]

def _capture(st, pose):
    offset = _rotate(pose[3:], [0.165,0,0])
    tip = [pose[i]+offset[i] for i in range(3)]
    best = 1.0
    choice = ''
    for name in st['velocity']:
        if any(arm['held']==name for arm in st['arms'].values()):
            continue
        p = st['objects'][name]
        dx,dy = tip[0]-p[0], tip[1]-p[1]
        angle = st['heading'][name]
        along = dx*math.sin(angle)+dy*math.cos(angle)
        across = dx*math.cos(angle)-dy*math.sin(angle)
        width = 0.033 if name=='tape_measure' else 0.023
        score = (across/width)**2 + (max(0,abs(along)-GRASP_LENGTH[name])/0.015)**2 + ((tip[2]-p[2])/0.031)**2
        if score < best:
            choice = name
            best = score
    return choice

def _arm_step(st, side, action, robot, dt):
    arm = st['arms'][side]
    old = arm['pose']
    pose = _track(old, _target(action,side,robot), dt)
    opening = action[side+'_ee_joint_state'][0]
    held = arm['held']
    if held:
        p = st['objects'][held]
        w,x,y,z = old[3:]
        inverse = [w,-x,-y,-z]
        local = _rotate(inverse, [p[i]-old[i] for i in range(3)])
        offset = _rotate(pose[3:], local)
        new = [pose[i]+offset[i] for i in range(3)]
        angle = st['heading'][held]
        axis = _rotate(pose[3:], _rotate(inverse,[math.sin(angle),math.cos(angle),0]))
        st['heading'][held] = math.atan2(axis[0],axis[1])
        st['velocity'][held] = [(new[i]-p[i])/dt for i in range(3)]
        st['objects'][held] = new
        if opening > 0.55:
            arm['held'] = ''
    elif opening < 0.4 and arm['opening'] >= 0.4:
        arm['held'] = _capture(st,pose)
    arm['opening'] = opening
    arm['pose'] = pose

def _free_step(st, name, dt):
    p = st['objects'][name]
    v = st['velocity'][name]
    floor = st['table']+HALF_HEIGHT[name]
    tray = st['objects']['toolbox']
    dx,dy = p[0]-tray[0],p[1]-tray[1]
    a = st['heading']['toolbox']
    if abs(dx*math.cos(a)-dy*math.sin(a)) < 0.145 and abs(dx*math.sin(a)+dy*math.cos(a)) < 0.135:
        floor += 0.023
    p[0] += dt*v[0]
    p[1] += dt*v[1]
    p[2] += dt*v[2]-4.905*dt*dt
    v[2] -= 9.81*dt
    if p[2] <= floor:
        p[2] = floor
        speed = (v[0]**2+v[1]**2)**0.5
        factor = max(0,1-4.5*dt/max(0.000001,speed))
        v[0] *= factor
        v[1] *= factor
        v[2] = 0.0

def predict(state, robot_state, actions, query_steps):
    st = copy.deepcopy(state)
    snapshots = {0:copy.deepcopy(st)}
    if not st['started']:
        for side in st['arms']:
            st['arms'][side]['pose'] = list(robot_state[side+'_ee_pose'])
            st['arms'][side]['opening'] = robot_state[side+'_ee_joint_state'][0]
        st['started'] = True
    wanted = set(query_steps)
    for k,action in enumerate(actions):
        dt = action.get('dt_s',0.04)
        for side in st['arms']:
            _arm_step(st,side,action,robot_state,dt)
        for name in st['velocity']:
            if all(arm['held']!=name for arm in st['arms'].values()):
                _free_step(st,name,dt)
        if k+1 in wanted:
            snapshots[k+1] = copy.deepcopy(st)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]

def readout(state):
    return {name:list(state['objects'][name]) for name in ('hammer','pliers','tape_measure','wrench','toolbox')}