import math
import copy

def readout(state):
    return {k:list(state['objects'][k]['p']) for k in ['hammer','pliers','tape_measure','wrench','toolbox']}

def _clip(x,a,b):
    return max(a,min(b,x))

def _rest(k):
    return {'hammer':0.765,'pliers':0.765,'wrench':0.763,'tape_measure':0.773,'toolbox':0.781}[k]

def _tip(p):
    w,x,y,z=p[3:7]
    return [p[0]+0.161*(1-2*(y*y+z*z)),p[1]+0.322*(x*y+w*z),p[2]+0.322*(x*z-w*y)]

def _floor(k,p,box):
    dx=abs(p[0]-box[0]); dy=abs(p[1]-box[1])
    if dx<0.148 and dy<0.145:
        if dx>0.119 or dy>0.12:
            return _rest(k)+0.049
        return _rest(k)+0.028
    return _rest(k)

def _attempt(s,arm,t):
    a=s['arms'][arm]
    best=100.0
    name=''
    limit=0.0
    other='right' if arm=='left' else 'left'
    for k,o in s['objects'].items():
        if k=='toolbox' or k==s['arms'][other]['held']:
            continue
        p=o['p']; dx=t[0]-p[0]; dy=t[1]-p[1]
        c=math.cos(o['yaw']); b=math.sin(o['yaw'])
        side=dx*c-dy*b; along=dy*c+dx*b
        if abs(t[2]-p[2])>0.027:
            continue
        ok=False; hold=0.0
        if k=='wrench':
            ok=abs(side)<0.044 and -0.078<along<0.046
            hold=0.34 if abs(along)<0.018 and abs(side)<0.023 else 0.095
            if along< -0.019:
                hold=0.084
        elif k=='hammer':
            ok=abs(side)<0.033 and -0.104<along<0.066
            hold=0.105 if along>0.005 else 0.24
        elif k=='pliers':
            ok=abs(side)<0.055 and -0.082<along<0.044
            if along< -0.038 and abs(side)>0.014:
                hold=0.285
            elif along< -0.028:
                hold=0.19
            else:
                hold=0.039
        elif k=='tape_measure':
            ok=abs(side)<0.024 and abs(along)<0.025
            hold=0.30
        score=abs(side)+0.26*abs(along)+0.6*abs(t[2]-p[2])
        if ok and score<best:
            best=score; name=k; limit=hold
    if name:
        o=s['objects'][name]; p=o['p']
        dx=p[0]-t[0]
        if name=='pliers' and limit<0.06:
            p[0]=t[0]+0.32*dx
            p[1]-=0.009
            o['yaw']+=0.56 if dx>0 else -0.56
        elif name=='pliers':
            p[0]=t[0]+_clip(dx,-0.024,0.024)
        elif name=='wrench':
            p[0]=t[0]+0.16*dx+0.002
        else:
            p[0]=t[0]+0.25*dx
        a['held']=name
        a['anchor']=list(t)
        a['offset']=[p[i]-t[i] for i in range(3)]
        a['limit']=limit
        a['travel']=0.0
        o['v']=[0.0,0.0,0.0]

def _release(s,a,slip):
    k=a['held']
    if not k:
        return
    o=s['objects'][k]
    if slip and k=='pliers':
        if a['limit']<0.06:
            o['v']=[0.025,-0.065,-0.035]
        else:
            o['v']=[0.045,0.015,-0.07]
            o['yaw']=1.47
    elif slip and k=='wrench':
        o['v'][0]*=0.5
        o['v'][1]-=0.025
    else:
        o['v']=[0.35*x for x in o['v']]
    a['held']=''
    a['travel']=0.0

def _arm_step(s,arm,cmd,dt):
    a=s['arms'][arm]; old=a['pose']
    target=cmd.get(arm+'_ee_pose',old)
    dist=math.sqrt(sum((target[i]-old[i])**2 for i in range(3)))
    alpha=min(0.92,0.85*dt/max(0.000001,dist))
    sign=1.0 if sum(old[i]*target[i] for i in range(3,7))>=0 else -1.0
    p=[old[i]+alpha*(target[i]-old[i]) for i in range(3)]
    q=[old[i]+alpha*(sign*target[i]-old[i]) for i in range(3,7)]
    norm=math.sqrt(sum(x*x for x in q))
    if norm>0.00001:
        p.extend([x/norm for x in q])
    else:
        p.extend(old[3:7])
    a['pose']=p
    t=_tip(p)
    g=cmd.get(arm+'_ee_joint_state',[a['open']])
    if isinstance(g,list) or isinstance(g,tuple):
        g=g[0]
    if g>0.55:
        if a['held']:
            _release(s,a,False)
        a['count']=0
    else:
        a['count']+=1
        if a['count']==3 and not a['held']:
            _attempt(s,arm,t)
    a['open']=g
    k=a['held']
    if not k:
        return
    o=s['objects'][k]; off=a['offset']; anchor=a['anchor']
    horizontal=math.sqrt((t[0]-anchor[0])**2+(t[1]-anchor[1])**2)
    lift=max(0.0,t[2]-anchor[2])
    a['travel']=max(a['travel'],lift+0.82*horizontal)
    pos=[t[i]+off[i] for i in range(3)]
    if k=='pliers' and a['limit']>0.15:
        swing=_clip(lift/0.14,0.0,1.0)
        pos[1]-=swing*(off[1]+0.012)
        pos[2]-=swing*0.046
        pos[0]+=0.015*swing
    if k=='wrench':
        pos[2]-=min(0.018,0.14*lift)
        pos[1]-=min(0.009,0.065*lift)
    pos[2]=max(_rest(k),pos[2])
    o['v']=[_clip((pos[i]-o['p'][i])/dt,-0.32,0.32) for i in range(3)]
    o['p']=pos
    if a['travel']>a['limit']:
        _release(s,a,True)

def _free(s,dt):
    box=s['objects']['toolbox']['p']
    held=[a['held'] for a in s['arms'].values()]
    for k,o in s['objects'].items():
        if k=='toolbox' or k in held:
            continue
        p=o['p']; v=o['v']
        floor=_floor(k,p,box)
        if p[2]<_rest(k)+0.003 and floor>p[2]+0.01:
            floor=_rest(k)
        if p[2]>floor+0.00001 or v[2]>0.0:
            p[0]+=v[0]*dt; p[1]+=v[1]*dt
            p[2]+=v[2]*dt-4.905*dt*dt
            v[2]-=9.81*dt
            if p[2]<=floor:
                p[2]=floor; v[2]=0.0
                v[0]*=0.28; v[1]*=0.28
        else:
            p[2]=floor; v[2]=0.0
            p[0]+=v[0]*dt; p[1]+=v[1]*dt
            v[0]*=0.18; v[1]*=0.18
        if abs(v[0])+abs(v[1])<0.0001:
            v[0]=0.0; v[1]=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for arm in ['left','right']:
            a=s['arms'][arm]
            a['pose']=list(robot_state.get(arm+'_ee_pose',a['pose']))
            g=robot_state.get(arm+'_ee_joint_state',[1.0])
            a['open']=g[0] if isinstance(g,list) or isinstance(g,tuple) else g
        s['started']=True
    wanted=set(query_steps); snapshots={}
    if 0 in wanted:
        snapshots[0]=copy.deepcopy(s)
    for i,cmd in enumerate(actions):
        dt=cmd.get('dt_s',0.04)
        _arm_step(s,'left',cmd,dt)
        _arm_step(s,'right',cmd,dt)
        _free(s,dt)
        if i+1 in wanted:
            snapshots[i+1]=copy.deepcopy(s)
    return [copy.deepcopy(snapshots.get(k,s)) for k in query_steps]