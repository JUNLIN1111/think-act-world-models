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
        return [0.123,0.033,0.01]
    if k=='brown_block':
        return [0.025,0.048,0.008]
    if k=='green_block':
        return [0.027,0.023,0.02]
    return [0.019,0.031,0.02]

def _local(o,x,y):
    c=math.cos(o['a'])
    t=math.sin(o['a'])
    dx=x-o['p'][0]
    dy=y-o['p'][1]
    return [c*dx+t*dy,-t*dx+c*dy]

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
        board=k in ('long_board','short_board')
        reach=0.15 if board else 0.16
        tip=[pose[i]+reach*direction[i] for i in range(3)]
        dz=abs(tip[2]-p[2])
        if dz>(0.017 if board else 0.021):
            continue
        dx=p[0]-tip[0]
        dy=p[1]-tip[1]
        across=dx*jaw[0]+dy*jaw[1]
        along=-dx*jaw[1]+dy*jaw[0]
        ax=abs(math.cos(o['a'])*jaw[0]+math.sin(o['a'])*jaw[1])
        if board:
            if ax>0.21 or abs(across)>0.019 or abs(along)>_dims(k)[0]-0.012:
                continue
            score=abs(across)+0.2*abs(along)+dz
        else:
            if k=='green_block':
                continue
            tol=0.025 if k!='brown_block' else 0.018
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
        h['lift']=0.0
    if g<0.23 and not h['latched']:
        h['latched']=True
        k=_choose(s,pose)
        if k:
            h['held']=k
            o=s['objects'][k]
            rel=[o['p'][i]-pose[i] for i in range(3)]
            u=_inv(q,rel)
            u[1]*=0.08
            h['base']=pose[2]
            h['lift']=0.0
            if k in ('long_board','short_board'):
                u[0]=0.15
            else:
                u[0]=0.16
                u[2]*=0.85
                o['a']*=0.2
            h['offset']=u
    k=h['held']
    if k:
        o=s['objects'][k]
        h['lift']=max(0.0,min(1.0,(pose[2]-h['base'])/0.11))
        offset=list(h['offset'])
        board=k in ('long_board','short_board')
        if board:
            direction=_rot(q,[1,0,0])
            pitch=math.atan2(-direction[0],-direction[2])
            sag=(0.48 if k=='long_board' else 0.12)*h['lift']
            o['tilt']=sag-pitch
            offset[0]+=0.002*h['lift']
        u=_rot(q,offset)
        p=[pose[i]+u[i] for i in range(3)]
        travel=math.sqrt(sum((pose[i]-old[i])**2 for i in range(3)))
        if board:
            p[2]-=min(0.002,travel*0.12)
            half=_dims(k)
            p[2]=max(p[2],0.764+half[2]*abs(math.cos(o['tilt']))+half[0]*abs(math.sin(o['tilt'])))
        else:
            p[2]=max(0.764+_dims(k)[2],p[2])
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
        floor=0.764+half
        if abs(o['tilt'])>0.0001:
            o['tilt']*=0.68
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
            o['tilt']=0.0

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