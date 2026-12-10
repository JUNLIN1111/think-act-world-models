import math
import copy

def _rot(q,u):
    w,x,y,z=q
    n=w*w+x*x+y*y+z*z
    if n<1e-12:
        return list(u)
    a,b,c=u
    tx=2*(y*c-z*b)/n
    ty=2*(z*a-x*c)/n
    tz=2*(x*b-y*a)/n
    return [a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx]

def _inv(q,u):
    return _rot([q[0],-q[1],-q[2],-q[3]],u)

def _dims(k):
    if k=='long_board':
        return [0.19,0.033,0.01]
    if k=='short_board':
        return [0.125,0.033,0.01]
    if k=='brown_block':
        return [0.025,0.048,0.01]
    if k=='green_block':
        return [0.027,0.023,0.02]
    return [0.019,0.032,0.02]

def _local(o,x,y):
    a=o['a']
    c=math.cos(a)
    s=math.sin(a)
    dx=x-o['p'][0]
    dy=y-o['p'][1]
    return [c*dx+s*dy,-s*dx+c*dy]

def _jointpose(j,side):
    a,b,c,d,e,f=j
    origin=-0.3 if side=='left' else 0.3
    r=0.275*math.sin(b)+0.255*math.sin(b-c)+0.058*math.cos(b-c-d)
    z=0.9215+0.275*(math.cos(b)-1)+0.255*math.sin(c-b)+0.058*math.sin(b-c-d)+0.24*math.sin(b)
    t=b-c-d
    h=(math.pi/2+a-f)/2
    return [origin-r*math.sin(a),-0.4523+r*math.cos(a),z,math.cos(h)*math.cos(t/2),-math.sin(h)*math.sin(t/2),math.cos(h)*math.sin(t/2),math.sin(h)*math.cos(t/2)]

def _choose(s,pose):
    q=pose[3:7]
    direction=_rot(q,[1,0,0])
    if direction[2]>-0.78:
        return ''
    jaw=_rot(q,[0,1,0])
    best=100.0
    selected=''
    for k,o in s['objects'].items():
        if any(h['held']==k for h in s['hands'].values()):
            continue
        p=o['p']
        isboard=k in ('long_board','short_board')
        reach=0.154 if isboard else 0.164
        tip=[pose[i]+reach*direction[i] for i in range(3)]
        dz=abs(tip[2]-p[2])
        if dz>(0.018 if isboard else 0.023):
            continue
        dx=p[0]-tip[0]
        dy=p[1]-tip[1]
        across=dx*jaw[0]+dy*jaw[1]
        along=-dx*jaw[1]+dy*jaw[0]
        ca=math.cos(o['a'])
        sa=math.sin(o['a'])
        ax=abs(ca*jaw[0]+sa*jaw[1])
        ay=abs(-sa*jaw[0]+ca*jaw[1])
        if isboard:
            if ax>0.2 or abs(across)>0.021 or abs(along)>_dims(k)[0]-0.012:
                continue
            score=abs(across)+0.2*abs(along)+dz
        else:
            if k=='green_block':
                continue
            tol=0.024 if k!='brown_block' else 0.018
            if abs(across)>tol or abs(along)>0.036 or ax<0.72:
                continue
            score=abs(across)+0.7*abs(along)+dz
        if score<best:
            selected=k
            best=score
    return selected

def _step_hand(s,side,pose,g):
    h=s['hands'][side]
    old=h['pose']
    q=pose[3:7]
    if g>0.76:
        h['held']=''
        h['latched']=False
    if g<0.23 and not h['latched']:
        h['latched']=True
        k=_choose(s,pose)
        if k:
            h['held']=k
            o=s['objects'][k]
            rel=[o['p'][i]-pose[i] for i in range(3)]
            u=_inv(q,rel)
            u[1]*=0.08
            if k in ('long_board','short_board'):
                u[0]=0.155
            else:
                u[0]=0.164
                u[2]*=0.85
                o['a']*=0.2
            h['offset']=u
    k=h['held']
    if k:
        o=s['objects'][k]
        u=_rot(q,h['offset'])
        p=[pose[i]+u[i] for i in range(3)]
        p[2]=max(0.76+_dims(k)[2],p[2])
        if k in ('long_board','short_board'):
            travel=math.sqrt(sum((pose[i]-old[i])**2 for i in range(3)))
            p[2]-=min(0.003,travel*0.12)
            p[2]=max(0.77,p[2])
        o['p']=p
        o['v']=0.0
    h['pose']=list(pose)
    h['g']=g

def _settle(s,dt):
    objects=s['objects']
    held=set(h['held'] for h in s['hands'].values())
    for k,o in objects.items():
        if k in held:
            continue
        p=o['p']
        half=_dims(k)[2]
        floor=0.76+half
        for other,b in objects.items():
            if other==k or other in held:
                continue
            bh=_dims(other)
            top=b['p'][2]+bh[2]
            if top>p[2]-half+0.006:
                continue
            x,y=_local(b,p[0],p[1])
            if abs(x)<bh[0]+0.003 and abs(y)<bh[1]+0.003:
                floor=max(floor,top+half)
        if p[2]>floor+0.00001:
            p[2]+=o['v']*dt-4.905*dt*dt
            o['v']-=9.81*dt
        if p[2]<=floor+0.00001:
            p[2]=floor
            o['v']=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in ('left','right'):
            h=s['hands'][side]
            h['pose']=list(robot_state[side+'_ee_pose'])
            h['g']=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    wanted=set(query_steps)
    out={}
    if 0 in wanted:
        out[0]=copy.deepcopy(s)
    for i,act in enumerate(actions):
        for side in ('right','left'):
            key=side+'_ee_pose'
            if key in act:
                pose=list(act[key])
            else:
                pose=_jointpose(act[side+'_arm_joint_state'],side)
            g=act[side+'_ee_joint_state'][0]
            _step_hand(s,side,pose,g)
        _settle(s,act.get('dt_s',0.04))
        if i+1 in wanted:
            out[i+1]=copy.deepcopy(s)
    return [copy.deepcopy(out[k]) for k in query_steps]

def readout(state):
    return {k:list(o['p']) for k,o in state['objects'].items()}