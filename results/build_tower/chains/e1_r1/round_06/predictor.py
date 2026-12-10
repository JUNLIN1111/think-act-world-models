import math
import copy

def _size(k):
    if k=='long_board': return [0.38,0.064,0.02]
    if k=='short_board': return [0.25,0.064,0.02]
    if k=='brown_block': return [0.05,0.105,0.02]
    if k=='green_block': return [0.048,0.048,0.038]
    return [0.036,0.072,0.035]

def _rot(q,v):
    w,x,y,z=q
    a,b,c=v
    t=2*(y*c-z*b)
    u=2*(z*a-x*c)
    r=2*(x*b-y*a)
    return [a+w*t+y*r-z*u,b+w*u+z*t-x*r,c+w*r+x*u-y*t]

def _relative(q,ref,v):
    return _rot(q,_rot([ref[0],-ref[1],-ref[2],-ref[3]],v))

def _inside(dx,dy,yaw,hx,hy):
    c=math.cos(yaw)
    s=math.sin(yaw)
    return abs(c*dx+s*dy)<=hx and abs(-s*dx+c*dy)<=hy

def _choose(s,p,occupied):
    best=''
    score=100.0
    axis=_rot(p[3:7],[1.0,0.0,0.0])
    if axis[2]>-0.85: return best
    for k in s['objects']:
        if k in occupied: continue
        v=s['objects'][k]
        d=_size(k)
        dx=p[0]-v[0]
        dy=p[1]-v[1]
        board=k in ('long_board','short_board')
        reach=0.149 if board else 0.1615
        dz=p[2]-v[2]-reach
        if abs(dz)>0.027: continue
        if board:
            if not _inside(dx,dy,s['yaw'][k],d[0]*0.46,0.023): continue
        else:
            if not _inside(dx,dy,s['yaw'][k],0.031,0.039): continue
        cost=dx*dx+dy*dy+2*dz*dz
        if cost<score:
            score=cost
            best=k
    return best

def _floor(s,k):
    p=s['objects'][k]
    d=_size(k)
    floor=0.765+d[2]*0.5
    for j in s['objects']:
        if k==j: continue
        b=s['objects'][j]
        e=_size(j)
        if b[2]>=p[2]-0.004: continue
        if _inside(p[0]-b[0],p[1]-b[1],s['yaw'][j],e[0]*0.5+d[0]*0.32,e[1]*0.5+d[1]*0.32):
            floor=max(floor,b[2]+0.5*(d[2]+e[2]))
    return floor

def _tick(s,a,last):
    dt=a.get('dt_s',0.04)
    occupied=set()
    for side in ('left','right'):
        h=s['hands'][side]
        g=a[side+'_ee_joint_state'][0]
        if h['held'] and g>0.76:
            h['held']=''
            h['age']=0
        if h['held']: occupied.add(h['held'])
    for side in ('left','right'):
        h=s['hands'][side]
        g=a[side+'_ee_joint_state'][0]
        p=a.get(side+'_ee_pose',last[side])
        if not h['held'] and g<0.27 and h['opening']>0.35:
            k=_choose(s,p,occupied)
            if k:
                h['held']=k
                occupied.add(k)
                h['reference']=list(p[3:7])
                h['offset']=[s['objects'][k][i]-p[i] for i in range(3)]
                h['age']=0
        k=h['held']
        if k:
            h['age']+=1
            v=s['objects'][k]
            board=k in ('long_board','short_board')
            if not board:
                h['offset'][0]*=0.56
                h['offset'][1]*=0.97
                s['yaw'][k]*=0.82
            off=_relative(p[3:7],h['reference'],h['offset'])
            target=[p[i]+off[i] for i in range(3)]
            if board:
                tilt=_relative(p[3:7],h['reference'],[0.0,0.0,-1.0])
                target[0]-=0.021*tilt[0]
                target[2]+=min(0.005,h['age']*0.00025)
                target[2]-=0.018*abs(tilt[0])
            elif side=='left' and p[0]>0.035:
                extension=max(0.0,min(1.0,(p[0]-0.035)/0.045))
                target[2]+=extension*min(0.014,max(0.0,1.045-p[2])*0.18)
                target[0]-=0.007*extension
                target[1]+=0.003*extension
            for i in range(3):
                v[i]=0.12*v[i]+0.88*target[i]
            v[2]=max(0.765+_size(k)[2]*0.5,v[2])
            s['vz'][k]=0.0
        h['opening']=g
        last[side]=list(p)
    for k in s['objects']:
        if k in occupied: continue
        v=s['objects'][k]
        floor=_floor(s,k)
        if v[2]>floor+0.00001:
            v[2]+=s['vz'][k]*dt-4.905*dt*dt
            s['vz'][k]-=9.81*dt
        if v[2]<=floor+0.00001:
            v[2]=floor
            s['vz'][k]=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    last={}
    for side in ('left','right'):
        last[side]=list(robot_state[side+'_ee_pose'])
    wanted=set(query_steps)
    out={}
    if 0 in wanted: out[0]=copy.deepcopy(s)
    for i,a in enumerate(actions):
        _tick(s,a,last)
        if i+1 in wanted: out[i+1]=copy.deepcopy(s)
    return [out[k] for k in query_steps]

def readout(state):
    return {k:list(state['objects'][k]) for k in state['objects']}
