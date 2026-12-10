import math
import copy

_HEIGHT={'hammer':0.015,'pliers':0.010,'wrench':0.009,'tape_measure':0.022,'toolbox':0.028}

def _clip(x,a,b):
    return max(a,min(b,x))

def _tip(p):
    w,x,y,z=p[3:7]
    return [p[0]+0.166*(1-2*(y*y+z*z)),p[1]+0.332*(x*y+w*z),p[2]+0.332*(x*z-w*y)]

def _local(p,o):
    dx=p[0]-o['p'][0]
    dy=p[1]-o['p'][1]
    c=math.cos(o['a'])
    s=math.sin(o['a'])
    return dx*c-dy*s,dx*s+dy*c

def _support(name,o,box):
    x,y=_local(o['p'],box)
    h=0.750+_HEIGHT[name]
    if abs(x)<0.143 and abs(y)<0.132 and o['p'][2]>0.775:
        return h+0.033
    if name=='pliers' and abs(x)<0.165 and abs(y)<0.15 and o['p'][2]>0.789:
        return h+0.044
    return h

def _grasp(name,o,t):
    x,y=_local(t,o)
    if abs(t[2]-o['p'][2])>0.024:
        return 0.0,''
    if name=='wrench':
        if -0.078<y<0.047 and abs(x)<0.037:
            if y < -0.026 or abs(x)>0.029:
                return 0.61,'weak'
            return 0.95-abs(x)*4,'held'
    elif name=='hammer':
        if -0.102<y<0.076 and abs(x)<0.032:
            return 0.8-abs(x)*5,'weak' if abs(y)>0.060 or abs(x)>0.020 else 'held'
    elif name=='pliers':
        if -0.084<y<0.066:
            spread=0.023 if y<0 else 0.008
            if abs(x)<0.020 and y>-0.056:
                return 0.82,'pinch' if y<0.008 else 'held'
            if abs(abs(x)-spread)<0.040 and y<0.004:
                return 0.69,'hook' if y < -0.050 else 'pinch'
    elif name=='tape_measure':
        if abs(x)<0.019 and abs(y)<0.026:
            return 0.9,'held'
    return 0.0,''

def _release(o):
    o['owner']=''
    o['mode']='fall'
    o['v']=[_clip(o['v'][0],-0.16,0.16)*0.48,_clip(o['v'][1],-0.16,0.16)*0.48,min(0.04,o['v'][2])]

def _advance_arm(s,side,cmd,dt):
    arm=s['arms'][side]
    old=arm['pose']
    target=cmd.get(side+'_ee_pose',old)
    g=cmd.get(side+'_ee_joint_state',[arm['g']])[0]
    d=math.sqrt(sum((target[i]-old[i])**2 for i in range(3)))
    f=min(1.0,0.035/max(d,0.000001))
    sign=1.0 if sum(old[i]*target[i] for i in range(3,7))>=0 else -1.0
    pose=[old[i]+f*(target[i]-old[i]) for i in range(3)]+[old[i]+f*(sign*target[i]-old[i]) for i in range(3,7)]
    norm=math.sqrt(sum(q*q for q in pose[3:]))
    if norm>0.00001:
        pose=pose[:3]+[q/norm for q in pose[3:]]
    else:
        pose=pose[:3]+old[3:]
    t=_tip(pose)
    prev=_tip(old)
    objects=s['objects']
    held=''
    for name in objects:
        if objects[name]['owner']==side:
            held=name
    if held:
        o=objects[held]
        if g>0.56:
            _release(o)
        else:
            before=o['p'][:]
            move=[t[i]-prev[i] for i in range(3)]
            o['lift']=max(o['lift'],t[2]+o['offset'][2]-(0.750+_HEIGHT[held]))
            mode=o['mode']
            gain={'weak':0.58,'pinch':0.65,'hook':0.88,'held':1.0}.get(mode,1.0)
            for i in range(3):
                o['p'][i]+=move[i]*gain
            rise=max(0.0,move[2])
            if mode=='hook':
                o['a']+=min(0.09,rise*12.0)
                o['p'][1]-=rise*0.35
                o['p'][0]-=rise*0.09
            if mode=='pinch':
                o['a']+=rise*7.0
                o['p'][1]-=rise*0.40
            if held=='wrench' and mode=='held':
                o['p'][1]-=rise*0.09
                o['p'][2]-=rise*0.045
            o['p'][2]=max(0.750+_HEIGHT[held],o['p'][2])
            o['v']=[(o['p'][i]-before[i])/dt for i in range(3)]
            limit={'weak':0.049,'pinch':0.055,'hook':0.195,'held':0.32}.get(mode,0.3)
            if o['lift']>limit or (mode=='hook' and abs(pose[3])>0.535):
                if mode=='hook':
                    o['v'][0]=-0.10
                    o['v'][1]=0.02
                _release(o)
    elif arm['g']>0.5 and g<=0.5:
        best=0.0
        chosen=''
        mode=''
        for name in objects:
            o=objects[name]
            if name=='toolbox' or o['owner'] or o['mode']=='fall':
                continue
            score,m=_grasp(name,o,t)
            if score>best:
                best=score
                chosen=name
                mode=m
        if chosen:
            o=objects[chosen]
            lateral,longitudinal=_local(t,o)
            if chosen in ('wrench','hammer'):
                o['p'][0]+=0.72*lateral*math.cos(o['a'])
                o['p'][1]-=0.72*lateral*math.sin(o['a'])
                o['a']*=0.55
            elif chosen=='pliers':
                o['p'][0]+=0.35*lateral
                if mode=='pinch':
                    o['a']+=0.24
                    o['p'][1]-=0.009
            o['owner']=side
            o['offset']=[o['p'][i]-t[i] for i in range(3)]
            o['mode']=mode
            o['lift']=0.0
            o['v']=[0.0,0.0,0.0]
    arm['pose']=pose
    arm['g']=g

def _free(s,dt):
    box=s['objects']['toolbox']
    for name in s['objects']:
        o=s['objects'][name]
        if name=='toolbox' or o['owner'] or o['mode']!='fall':
            continue
        floor=_support(name,o,box)
        p=o['p']
        v=o['v']
        for i in range(2):
            p[i]+=dt*v[i]
        p[2]+=dt*v[2]-4.905*dt*dt
        v[2]-=9.81*dt
        if p[2]<=floor:
            p[2]=floor
            if name=='wrench' and o['lift']>0.12:
                bx,by=_local(p,box)
                if -0.235<bx<-0.145 and abs(by)<0.17:
                    p[0]-=0.007
                    p[1]-=0.023
            o['mode']='rest'
            o['v']=[0.0,0.0,0.0]
            o['lift']=0.0
            o['offset']=[0.0,0.0,0.0]

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    for side in ('left','right'):
        if side+'_ee_pose' in robot_state:
            s['arms'][side]['pose']=list(robot_state[side+'_ee_pose'])
        if side+'_ee_joint_state' in robot_state:
            s['arms'][side]['g']=robot_state[side+'_ee_joint_state'][0]
    wanted=set(query_steps)
    result={}
    if 0 in wanted:
        result[0]=copy.deepcopy(s)
    for k,command in enumerate(actions):
        dt=command.get('dt_s',0.04)
        for side in ('left','right'):
            _advance_arm(s,side,command,dt)
        _free(s,dt)
        if k+1 in wanted:
            result[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(result[k]) for k in query_steps]

def readout(state):
    return {name:list(state['objects'][name]['p']) for name in ('hammer','pliers','tape_measure','wrench','toolbox')}
