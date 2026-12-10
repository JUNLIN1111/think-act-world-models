import copy
import math

def readout(state):
    return {name: list(point) for name, point in state['objects'].items()}

def _tip(pose):
    w, x, y, z = pose[3:]
    axis = [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
    return [pose[i]+0.155*axis[i] for i in range(3)]

def _capture(s, tip):
    candidates = []
    for name, length, width in [('hammer',0.126,0.018), ('wrench',0.088,0.019), ('pliers',0.081,0.025), ('tape_measure',0.032,0.031)]:
        p = s['objects'][name]
        dx, dy = tip[0]-p[0], tip[1]-p[1]
        angle = s['heading'][name]
        across = dx*math.cos(angle)-dy*math.sin(angle)
        along = dx*math.sin(angle)+dy*math.cos(angle)
        if abs(across)<width and abs(along)<length and abs(tip[2]-p[2])<0.028:
            if all(hand['held']!=name for hand in s['hands'].values()):
                candidates.append((abs(across)+0.1*abs(along), name))
    return min(candidates)[1] if candidates else ''

def _move(s, side, cmd, dt):
    hand = s['hands'][side]
    old = hand['pose']
    goal = cmd.get(side+'_ee_pose', old)
    distance = sum((goal[i]-old[i])**2 for i in range(3))**0.5
    gain = min(0.94, 0.85*dt/max(distance,0.00001))
    pose = [old[i]+gain*(goal[i]-old[i]) for i in range(3)]
    sign = 1 if sum(old[i]*goal[i] for i in range(3,7))>=0 else -1
    q = [old[i]+min(0.92,gain+0.15)*(sign*goal[i]-old[i]) for i in range(3,7)]
    norm = sum(v*v for v in q)**0.5
    pose.extend([v/max(0.00001,norm) for v in q])
    before = _tip(old)
    after = _tip(pose)
    delta = [after[i]-before[i] for i in range(3)]
    grip = cmd.get(side+'_ee_joint_state',[hand['grip']])[0]
    if grip>0.55:
        hand['held'] = ''
    elif hand['grip']>0.55:
        hand['held'] = _capture(s,after)
        hand['lift'] = 0.0
        if hand['held']:
            s['vz'][hand['held']] = 0.0
    name = hand['held']
    if name:
        p = s['objects'][name]
        for i in range(3):
            p[i] += delta[i]
        rise = max(0.0,delta[2])
        hand['lift'] += rise
        if name=='wrench':
            angle = s['heading'][name]
            p[0] -= 0.55*rise*math.sin(angle)
            p[1] -= 0.55*rise*math.cos(angle)
            p[2] -= 0.5*rise
            if hand['lift']>0.041:
                hand['held'] = ''
                p[0] += 0.012*math.cos(angle)-0.006*math.sin(angle)
                p[1] -= 0.012*math.sin(angle)+0.006*math.cos(angle)
        p[2] = max(s['rest'][name],p[2])
    hand['grip'] = grip
    hand['pose'] = pose

def predict(state, robot_state, actions, query_steps):
    s = copy.deepcopy(state)
    saved = {0:copy.deepcopy(s)}
    if not s['started']:
        for side, hand in s['hands'].items():
            hand['pose'] = list(robot_state[side+'_ee_pose'])
            hand['grip'] = robot_state[side+'_ee_joint_state'][0]
        s['started'] = True
    wanted = set(query_steps)
    for k, cmd in enumerate(actions):
        dt = cmd.get('dt_s',0.04)
        for side in ('left','right'):
            _move(s,side,cmd,dt)
        box = s['objects']['toolbox']
        for name, p in s['objects'].items():
            if name=='toolbox' or any(hand['held']==name for hand in s['hands'].values()):
                continue
            floor = s['rest'][name]
            if abs(p[0]-box[0])<0.14 and abs(p[1]-box[1])<0.14:
                floor += 0.019
            p[2] += s['vz'][name]*dt-4.905*dt*dt
            s['vz'][name] -= 9.81*dt
            if p[2]<=floor:
                p[2] = floor
                s['vz'][name] = 0.0
        if k+1 in wanted:
            saved[k+1] = copy.deepcopy(s)
    return [copy.deepcopy(saved[k]) for k in query_steps]