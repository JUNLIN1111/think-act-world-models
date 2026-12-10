import math
import copy

def _dims(k):
    if k=='long_board': return [0.38,0.07,0.02]
    if k=='short_board': return [0.25,0.07,0.02]
    if k=='brown_block': return [0.1,0.05,0.02]
    if k=='green_block': return [0.05,0.05,0.04]
    return [0.04,0.06,0.04]

def _unit(q):
    n=math.sqrt(sum(v*v for v in q))
    return [v/max(n,1e-12) for v in q]

def _inv(q):
    return [q[0],-q[1],-q[2],-q[3]]

def _mul(a,b):
    w,x,y,z=a
    r,i,j,k=b
    return [w*r-x*i-y*j-z*k,w*i+x*r+y*k-z*j,w*j-x*k+y*r+z*i,w*k+x*j-y*i+z*r]

def _rot(q,v):
    return _mul(_mul(q,[0.0]+list(v)),_inv(q))[1:]

def _add(a,b):
    return [a[i]+b[i] for i in range(3)]

def _sub(a,b):
    return [a[i]-b[i] for i in range(3)]

def _local(dx,dy,a):
    c=math.cos(a)
    s=math.sin(a)
    return [c*dx+s*dy,-s*dx+c*dy]

def _tip(p):
    return _add(p[:3],_rot(_unit(p[3:7]),[0.154,0.0,0.0]))

def _width(k,a):
    d=_dims(k)
    return abs(math.cos(a))*d[0]+abs(math.sin(a))*d[1]

def _find(s,p):
    t=_tip(p)
    q=_unit(p[3:7])
    jaw=_rot(q,[0.0,1.0,0.0])
    axis=math.atan2(jaw[1],jaw[0])
    best=''
    cost=100.0
    for k in s['objects']:
        if any(s['hands'][h]['id']==k for h in s['hands']): continue
        v=s['objects'][k]
        d=_dims(k)
        a=s['yaw'][k]
        dx,dy=_local(t[0]-v[0],t[1]-v[1],a)
        dz=t[2]-v[2]
        if abs(dx)>d[0]*0.5+0.008 or abs(dy)>d[1]*0.5+0.008: continue
        if dz>0.023 or dz< -0.03: continue
        width=_width(k,axis-a)
        if width>0.103: continue
        across=abs((v[0]-t[0])*jaw[0]+(v[1]-t[1])*jaw[1])
        if across>max(0.013,(0.105-width)*0.5+0.003): continue
        score=abs(dz)+across+0.15*(abs(dx)+abs(dy))
        if score<cost:
            cost=score
            best=k
    return best

def _support(s,k,v):
    d=_dims(k)
    floor=0.76+d[2]*0.5
    for j in s['objects']:
        if j==k: continue
        w=s['objects'][j]
        e=_dims(j)
        if w[2]>=v[2]-0.002: continue
        x,y=_local(v[0]-w[0],v[1]-w[1],s['yaw'][j])
        a=s['yaw'][k]-s['yaw'][j]
        if abs(x)<e[0]*0.5+0.35*_width(k,a) and abs(y)<e[1]*0.5+0.35*_width(k,a+math.pi*0.5):
            floor=max(floor,w[2]+(e[2]+d[2])*0.5)
    return floor

def _advance(s,poses,cmd,dt):
    for side in ['left','right']:
        h=s['hands'][side]
        p=poses[side]
        q=_unit(p[3:7])
        g=cmd[side+'_ee_joint_state'][0]
        if h['id'] and g>0.78:
            h['id']=''
        if not h['id'] and g<0.3 and h['grip']>0.3:
            k=_find(s,p)
            if k:
                h['id']=k
                h['offset']=_rot(_inv(q),_sub(s['objects'][k],p[:3]))
                h['q']=q[:]
                h['angle']=s['yaw'][k]
        h['grip']=g
    held=set()
    for side in ['left','right']:
        h=s['hands'][side]
        k=h['id']
        if not k: continue
        held.add(k)
        p=poses[side]
        q=_unit(p[3:7])
        v=_add(p[:3],_rot(q,h['offset']))
        rel=_mul(q,_inv(h['q']))
        direction=_rot(rel,[math.cos(h['angle']),math.sin(h['angle']),0.0])
        s['yaw'][k]=math.atan2(direction[1],direction[0])
        if k=='long_board':
            tilt=math.asin(max(-1.0,min(1.0,direction[2])))
            other='left' if side=='right' else 'right'
            tip=_tip(poses[other])
            x,y=_local(tip[0]-v[0],tip[1]-v[1],s['yaw'][k])
            if -0.27<x< -0.12 and abs(y)<0.065 and tip[2]<v[2]+0.025 and v[2]>0.81:
                s['board_tilt']=max(s['board_tilt'],min(0.31,(v[2]-tip[2]+0.012)/max(0.12,abs(x))))
            tilt+=s['board_tilt']
            v[2]=max(v[2],0.77+0.19*abs(math.sin(tilt)))
        v[2]=max(v[2],0.76+_dims(k)[2]*0.5)
        s['objects'][k]=v
        s['vz'][k]=0.0
    for k in s['objects']:
        if k in held: continue
        v=s['objects'][k]
        floor=_support(s,k,v)
        speed=s['vz'][k]
        z=v[2]+speed*dt-4.905*dt*dt
        if z<=floor:
            v[2]=floor
            s['vz'][k]=0.0
        else:
            v[2]=z
            s['vz'][k]=speed-9.81*dt
        if k=='long_board' and v[2]<=floor+0.001:
            s['board_tilt']=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    poses={}
    for side in ['left','right']:
        poses[side]=list(robot_state[side+'_ee_pose'])
    wanted=set(query_steps)
    result={}
    if 0 in wanted: result[0]=copy.deepcopy(s)
    for i,cmd in enumerate(actions):
        for side in ['left','right']:
            key=side+'_ee_pose'
            if key in cmd:
                poses[side]=list(cmd[key])
        _advance(s,poses,cmd,cmd.get('dt_s',0.04))
        if i+1 in wanted: result[i+1]=copy.deepcopy(s)
    return [copy.deepcopy(result[k]) for k in query_steps]

def readout(state):
    return {k:list(state['objects'][k]) for k in state['objects']}