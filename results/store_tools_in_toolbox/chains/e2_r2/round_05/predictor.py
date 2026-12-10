import math
import copy

HEIGHT = {'hammer': 0.018, 'pliers': 0.011, 'wrench': 0.009, 'tape_measure': 0.018}
LENGTH = {'hammer': 0.112, 'pliers': 0.08, 'wrench': 0.088, 'tape_measure': 0.03}

def readout(state):
    return {name: list(p) for name, p in state['objects'].items()}

def _tip(p):
    w, x, y, z = p[3:7]
    return [p[0] + 0.174 * (1 - 2 * (y*y + z*z)),
            p[1] + 0.348 * (x*y + w*z),
            p[2] + 0.348 * (x*z - w*y)]

def _coordinates(s, name, tip):
    p = s['objects'][name]
    a = s['heading'][name]
    dx = tip[0] - p[0]
    dy = tip[1] - p[1]
    return dx*math.cos(a) - dy*math.sin(a), dx*math.sin(a) + dy*math.cos(a)

def _grasp(s, side, tip):
    best = ''
    score = 1.0
    for name in HEIGHT:
        if s['owner'][name] or abs(tip[2] - s['objects'][name][2]) > 0.031:
            continue
        cross, along = _coordinates(s, name, tip)
        width = 0.029 if name == 'tape_measure' else 0.037
        value = (cross/width)**2 + (along/(LENGTH[name] + 0.004))**4
        if value < score:
            best = name
            score = value
    if best:
        s['owner'][best] = side
        s['along'][side] = _coordinates(s, best, tip)[1]
        s['vz'][best] = 0.0

def _reach(q):
    elbow = q[1] - q[2]
    wrist = elbow + q[3]
    r = 0.26*math.sin(q[1]) + 0.23*math.sin(elbow) + 0.09*math.cos(wrist)
    return [-r*math.sin(q[0]), r*math.cos(q[0]),
            0.26*math.cos(q[1]) - 0.23*math.cos(elbow) + 0.09*math.sin(wrist)]

def _target(side, action, robot):
    key = side + '_ee_pose'
    if key in action:
        return action[key]
    home = robot[key]
    key = side + '_arm_joint_state'
    reach = _reach(action[key])
    initial = _reach(robot[key])
    return [home[i] + reach[i] - initial[i] for i in range(3)] + list(home[3:7])

def _arm(s, side, action, robot, dt):
    old = s['arms'][side]
    target = _target(side, action, robot)
    delta = [target[i] - old[i] for i in range(3)]
    distance = sum(d*d for d in delta)**0.5
    scale = min(0.96, 0.95*dt/max(0.000001, distance))
    pose = [old[i] + scale*delta[i] for i in range(3)] + list(target[3:7])
    s['arms'][side] = pose
    prev = _tip(old)
    tip = _tip(pose)
    move = [tip[i] - prev[i] for i in range(3)]
    opening = action[side + '_ee_joint_state'][0]
    for name in HEIGHT:
        if s['owner'][name] != side:
            continue
        p = s['objects'][name]
        height = p[2] - s['table'] - HEIGHT[name]
        unstable = (name == 'wrench' and abs(s['along'][side]) > 0.038
                    and height > 0.045 and abs(move[0]) + abs(move[1]) > 0.002)
        if opening > 0.55 or unstable:
            s['owner'][name] = ''
            s['along'][side] = 0.0
            continue
        for i in range(3):
            p[i] += move[i]
        s['vz'][name] = move[2]/dt
    if opening < 0.45 and s['opening'][side] >= 0.45:
        _grasp(s, side, tip)
    s['opening'][side] = opening

def predict(state, robot_state, actions, query_steps):
    s = copy.deepcopy(state)
    out = {0: copy.deepcopy(s)}
    wanted = set(query_steps)
    if not s['started']:
        for side in ('left', 'right'):
            s['arms'][side] = list(robot_state[side + '_ee_pose'])
            s['opening'][side] = robot_state[side + '_ee_joint_state'][0]
        s['started'] = True
    for k, action in enumerate(actions):
        dt = action.get('dt_s', 0.04)
        for side in ('left', 'right'):
            _arm(s, side, action, robot_state, dt)
        for name in HEIGHT:
            if s['owner'][name]:
                continue
            p = s['objects'][name]
            cross, along = _coordinates(s, 'toolbox', p)
            floor = s['table'] + HEIGHT[name]
            if abs(cross) < 0.14 and abs(along) < 0.13:
                floor += 0.025
            p[2] += s['vz'][name]*dt - 4.905*dt*dt
            s['vz'][name] -= 9.81*dt
            if p[2] <= floor:
                p[2] = floor
                s['vz'][name] = 0.0
        if k + 1 in wanted:
            out[k + 1] = copy.deepcopy(s)
    return [copy.deepcopy(out[k]) for k in query_steps]