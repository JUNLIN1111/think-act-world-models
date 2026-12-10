import math
import copy

def readout(state):
    return {k:list(o['p']) for k,o in state['objects'].items()}

def _size(k):
    if k=='long_board': return [.19,.033,.01]
    if k=='short_board': return [.123,.033,.01]
    if k=='brown_block': return [.025,.049,.01]
    if k=='green_block': return [.025,.02,.02]
    return [.019,.032,.02]

def _rot(q,v):
    w,x,y,z=q
    n=max(1e-12,w*w+x*x+y*y+z*z)
    a,b,c=v
    i=2*(y*c-z*b)/n
    j=2*(z*a-x*c)/n
    k=2*(x*b-y*a)/n
    return [a+w*i+y*k-z*j,b+w*j+z*i-x*k,c+w*k+x*j-y*i]

def _inverse(q,v):
    return _rot([q[0],-q[1],-q[2],-q[3]],v)

def _plus(a,b):
    return [a[i]+b[i] for i in range(3)]

def _minus(a,b):
    return [a[i]-b[i] for i in range(3)]

def _extent(k,o):
    a,b,h=_size(k)
    c=abs(math.cos(o['yaw']))
    s=abs(math.sin(o['yaw']))
    return [a*c+b*s,a*s+b*c,h]

def _project_width(k,o,axis):
    a,b,h=_size(k)
    c=math.cos(o['yaw'])
    t=math.sin(o['yaw'])
    return a*abs(axis[0]*c+axis[1]*t)+b*abs(axis[1]*c-axis[0]*t)+h*abs(axis[2])

def _grasp(s,side,p):
    q=p[3:7]
    direction=_rot(q,[1,0,0])
    if direction[2]>-.8: return ''
    axis=_rot(q,[0,1,0])
    best=''
    cost=100.0
    for k,o in s['objects'].items():
        if o['owner']: continue
        depth,cross,along=_inverse(q,_minus(o['p'],p))
        board=k in ('long_board','short_board')
        expected=.154 if board or k=='brown_block' else .164
        if abs(depth-expected)>.021: continue
        width=_project_width(k,o,axis)
        if width>.049: continue
        if board:
            if abs(cross)>.017 or abs(along)>_size(k)[0]-.012: continue
        else:
            if abs(cross)>.024 or abs(along)>.029: continue
            if abs(cross)+width>.050: continue
        score=2*abs(cross)+.65*abs(along)+abs(depth-expected)
        if score<cost:
            best=k
            cost=score
    return best

def _support(s,k,o):
    h=_size(k)[2]
    floor=.76+h
    a=_extent(k,o)
    for name,b in s['objects'].items():
        if name==k or b['owner']: continue
        e=_extent(name,b)
        top=b['p'][2]+e[2]
        if top>o['p'][2]-h+.008: continue
        if abs(o['p'][0]-b['p'][0])<a[0]+e[0]-.006 and abs(o['p'][1]-b['p'][1])<a[1]+e[1]-.006:
            floor=max(floor,top+h)
    return floor

def _joint_pose(side,j):
    a,b,c,d,e,f=j
    base=-.3 if side=='left' else .3
    r=.28*math.sin(b)+.25*math.sin(b-c)+.075*math.cos(b-c-d)
    z=.92+.28*math.cos(b)-.25*math.cos(b-c)-.075*math.sin(b-c-d)
    yaw=1.57079632679+a-f
    pitch=b-c-d
    u=math.cos(yaw*.5)
    v=math.sin(yaw*.5)
    m=math.cos(pitch*.5)
    n=math.sin(pitch*.5)
    return [base-r*math.sin(a),-.455+r*math.cos(a),z,u*m,-v*n,u*n,v*m]

def _tick(s,action):
    dt=action.get('dt_s',.04)
    for side in ('left','right'):
        hand=s['hands'][side]
        old=hand['pose']
        if side+'_ee_pose' in action:
            p=list(action[side+'_ee_pose'])
        elif side+'_arm_joint_state' in action:
            p=_joint_pose(side,action[side+'_arm_joint_state'])
        else:
            p=list(old)
        g=action.get(side+'_ee_joint_state',[hand['gap']])[0]
        previous=hand['gap']
        hand['pose']=p
        hand['gap']=g
        k=hand['held']
        if k and g>.78:
            o=s['objects'][k]
            o['owner']=''
            o['vz']=max(-.18,min(.18,(p[2]-old[2])/max(dt,.0001)))
            hand['held']=''
            hand['age']=0
            hand['offset']=[0.0,0.0,0.0]
            k=''
        if not k and g<.28 and previous>.7:
            k=_grasp(s,side,p)
            if k:
                o=s['objects'][k]
                o['owner']=side
                hand['held']=k
                hand['age']=0
                off=_inverse(p[3:7],_minus(o['p'],p))
                off[1]*=.12
                hand['offset']=off
        if k:
            o=s['objects'][k]
            hand['age']+=1
            off=list(hand['offset'])
            board=k in ('long_board','short_board')
            if board:
                off[0]+=min(.003,hand['age']*.000045)
            target=_plus(p,_rot(p[3:7],off))
            target[2]=max(.76+_size(k)[2],target[2])
            o['p']=target
            o['vz']=0.0
            axis=_rot(p[3:7],[0,1,0])
            if board:
                o['yaw']=math.atan2(-axis[0],axis[1])
            else:
                o['yaw']=math.atan2(axis[1],axis[0])%math.pi
    for k,o in s['objects'].items():
        if o['owner']: continue
        floor=_support(s,k,o)
        if o['p'][2]>floor+.00005 or o['vz']!=0:
            o['p'][2]+=o['vz']*dt-4.905*dt*dt
            o['vz']-=9.81*dt
            if o['p'][2]<=floor:
                o['p'][2]=floor
                o['vz']=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in ('left','right'):
            h=s['hands'][side]
            h['pose']=list(robot_state.get(side+'_ee_pose',h['pose']))
            h['gap']=robot_state.get(side+'_ee_joint_state',[h['gap']])[0]
        s['started']=True
    requested=set(query_steps)
    answers={}
    if 0 in requested: answers[0]=copy.deepcopy(s)
    for i,a in enumerate(actions):
        _tick(s,a)
        if i+1 in requested: answers[i+1]=copy.deepcopy(s)
    return [copy.deepcopy(answers[k]) for k in query_steps]