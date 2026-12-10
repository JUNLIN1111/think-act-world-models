import math
import copy

_HEIGHT = {'wrench':0.007, 'hammer':0.014, 'pliers':0.009, 'tape_measure':0.020}
_LENGTH = {'wrench':0.095, 'hammer':0.13, 'pliers':0.083, 'tape_measure':0.031}
_WIDTH = {'wrench':0.028, 'hammer':0.028, 'pliers':0.035, 'tape_measure':0.032}

def _tip(pose):
    w,x,y,z = pose[3:7]
    axis = [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
    return [pose[i]+0.158*axis[i] for i in range(3)]

def _joint_point(joints):
    a,b,c,d,e,f = joints
    radius = 0.245*math.sin(b)+0.235*math.cos(b-c)+0.065*math.cos(b-c+d)
    height = 0.245*math.cos(b)-0.235*math.sin(b-c)-0.065*math.sin(b-c+d)
    return [-radius*math.sin(a), radius*math.cos(a), height]

def _advance(state, robot, command, side, dt):
    hand = state['hands'][side]
    old = hand['pose']
    if side+'_ee_pose' in command:
        goal = command[side+'_ee_pose']
    else:
        anchor = robot[side+'_ee_pose']
        start = _joint_point(robot[side+'_arm_joint_state'])
        end = _joint_point(command[side+'_arm_joint_state'])
        goal = [anchor[i]+end[i]-start[i] for i in range(3)]+list(anchor[3:7])
    distance = sum((goal[i]-old[i])**2 for i in range(3))**0.5
    gain = min(0.89, 0.055/max(distance, 0.000001))
    pose = [old[i]+gain*(goal[i]-old[i]) for i in range(3)]+list(goal[3:7])
    tip = _tip(pose)
    last = _tip(old)
    delta = [tip[i]-last[i] for i in range(3)]
    opening = command[side+'_ee_joint_state'][0]
    held = hand['held']
    if held:
        hand['travel'] += (delta[0]**2+delta[1]**2)**0.5
        slipped = hand['travel'] > hand['limit']
        if opening > 0.5 or slipped:
            hand['held'] = ''
            velocity = [d/dt for d in delta]
            if held == 'wrench' and slipped:
                angle = state['heading'][held]
                velocity[0] -= 0.33*math.sin(angle)
                velocity[1] -= 0.33*math.cos(angle)
            state['velocity'][held] = velocity
        else:
            p = state['objects'][held]
            for i in range(3):
                p[i] += delta[i]
            p[2] = max(p[2], state['table']+_HEIGHT[held])
    elif opening < 0.45 and hand['opening'] >= 0.45:
        best = 1.0
        candidate = ''
        for name in _HEIGHT:
            if any(other['held']==name for other in state['hands'].values()):
                continue
            p = state['objects'][name]
            dx,dy = tip[0]-p[0],tip[1]-p[1]
            angle = state['heading'][name]
            cross = dx*math.cos(angle)-dy*math.sin(angle)
            along = dx*math.sin(angle)+dy*math.cos(angle)
            score = max(abs(cross)/_WIDTH[name], abs(along)/_LENGTH[name], abs(tip[2]-p[2])/0.025)
            if score < best:
                best = score
                candidate = name
                offset = abs(along)
        if candidate:
            hand['held'] = candidate
            hand['travel'] = 0.0
            hand['limit'] = max(0.013,min(0.32,0.37-10.5*offset)) if candidate=='wrench' else 2.0
    hand['opening'] = opening
    hand['pose'] = pose

def predict(state, robot_state, actions, query_steps):
    s = copy.deepcopy(state)
    saved = {0:copy.deepcopy(s)}
    wanted = set(query_steps)
    if not s['started']:
        for side,hand in s['hands'].items():
            hand['pose'] = list(robot_state[side+'_ee_pose'])
            hand['opening'] = robot_state[side+'_ee_joint_state'][0]
        s['started'] = True
    for k,command in enumerate(actions):
        dt = command.get('dt_s',0.04)
        for side in ('left','right'):
            _advance(s,robot_state,command,side,dt)
        box = s['objects']['toolbox']
        for name in _HEIGHT:
            if any(hand['held']==name for hand in s['hands'].values()):
                s['velocity'][name] = [0.0,0.0,0.0]
                continue
            p = s['objects'][name]
            v = s['velocity'][name]
            p[0] += v[0]*dt
            p[1] += v[1]*dt
            ground = s['table']+_HEIGHT[name]
            if abs(p[0]-box[0])<0.14 and abs(p[1]-box[1])<0.13:
                ground += 0.018
            p[2] += v[2]*dt-4.905*dt*dt
            v[2] -= 9.81*dt
            if p[2] <= ground:
                p[2] = ground
                s['velocity'][name] = [0.0,0.0,0.0]
        if k+1 in wanted:
            saved[k+1] = copy.deepcopy(s)
    return [copy.deepcopy(saved[k]) for k in query_steps]

def readout(state):
    return {name:list(state['objects'][name]) for name in ('hammer','pliers','tape_measure','wrench','toolbox')}