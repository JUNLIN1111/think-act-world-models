import math
import copy

def readout(state):
    return {name:list(obj['p']) for name,obj in state['objects'].items()}

def _axis(q):
    w,x,y,z=q
    return [1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]

def _pose(action,side,hand):
    key=side+'_ee_pose'
    if key in action:
        return list(action[key])
    return list(hand['pose'])

def _choose(s,side,e):
    best=''
    score=100.0
    axis=_axis(e[3:])
    if axis[2]>-0.84:
        return best
    for name,o in s['objects'].items():
        if any(h['held']==name for h in s['hands'].values()):
            continue
        p=o['p']
        dx=p[0]-e[0]
        dy=p[1]-e[1]
        dz=e[2]-p[2]
        if dz<0.125 or dz>0.184:
            continue
        a=o['yaw']
        across=dx*math.cos(a)+dy*math.sin(a)
        along=-dx*math.sin(a)+dy*math.cos(a)
        if name in ('long_board','short_board'):
            if abs(e[4])>0.28:
                continue
            length=0.19 if name=='long_board' else 0.125
            if abs(across)>length-0.012 or abs(along)>0.021:
                continue
            cost=abs(across)*0.3+abs(along)+abs(dz-0.154)
        else:
            if name=='brown_block' and dz>0.164:
                continue
            if name=='green_block':
                continue
            if abs(across)>0.029 or abs(along)>0.034 or abs(dx)>0.036:
                continue
            cost=abs(across)+0.65*abs(along)+abs(dz-0.163)
        if cost<score:
            best=name
            score=cost
    return best

def _carry(s,h,e,side):
    name=h['held']
    o=s['objects'][name]
    d=h['offset']
    h['lift']=max(h['lift'],e[2]+d[2]-o['floor'])
    if name in ('long_board','short_board'):
        axis=_axis(e[3:])
        angle=math.atan2(-axis[0],-axis[2])
        f=min(1.0,max(0.0,h['lift']/0.095))
        sag=0.39*f if name=='long_board' else 0.09*f
        s['pitch']=sag-angle*0.62
        length=-d[2]-0.012*f
        x=e[0]+d[0]*math.cos(angle)-length*math.sin(angle)
        y=e[1]+d[1]
        z=e[2]-length*math.cos(angle)-d[0]*math.sin(angle)
        o['p']=[x,y,max(o['floor'],z)]
    else:
        f=min(1.0,max(0.0,h['lift']/0.035))
        reach=max(0.0,e[0]+0.3) if side=='left' else max(0.0,0.3-e[0])
        extension=min(1.0,max(0.0,(reach-0.32)/0.06))*min(1.0,max(0.0,(e[2]-0.985)/0.06))
        sign=-1.0 if side=='left' else 1.0
        x=e[0]+d[0]*(1-0.92*f)+sign*0.009*extension
        y=e[1]+d[1]*(1-0.12*f)-0.004*extension
        z=e[2]+d[2]-0.002*f-0.014*extension
        o['p']=[x,y,max(o['floor'],z)]
        o['yaw']*=0.84
    o['vz']=0.0

def _advance(s,action):
    dt=action.get('dt_s',0.04)
    for side in ('right','left'):
        h=s['hands'][side]
        old=h['pose']
        target=_pose(action,side,h)
        if sum(old[i]*target[i] for i in range(3,7))<0:
            target[3:]=[-x for x in target[3:]]
        e=[0.88*target[i]+0.12*old[i] for i in range(7)]
        norm=math.sqrt(sum(x*x for x in e[3:]))
        if norm>0.0001:
            e[3:]=[x/norm for x in e[3:]]
        g=action.get(side+'_ee_joint_state',[h['gap']])
        if isinstance(g,(tuple,list)):
            g=g[0]
        if h['held'] and g>0.79:
            h['held']=''
            h['lift']=0.0
        if not h['held'] and g<0.22 and h['gap']>0.65:
            name=_choose(s,side,e)
            if name:
                h['held']=name
                h['offset']=[s['objects'][name]['p'][i]-e[i] for i in range(3)]
                h['lift']=0.0
        if h['held']:
            _carry(s,h,e,side)
        h['gap']=float(g)
        h['pose']=e
    attached=set(h['held'] for h in s['hands'].values())
    for name,o in s['objects'].items():
        if name in attached:
            continue
        p=o['p']
        support=o['floor']
        if p[2]>support+0.001:
            for other,b in s['objects'].items():
                if other==name or other in attached:
                    continue
                q=b['p']
                if other in ('short_board','long_board'):
                    half=0.125 if other=='short_board' else 0.19
                    dx=p[0]-q[0]
                    dy=p[1]-q[1]
                    a=b['yaw']
                    if abs(dx*math.cos(a)+dy*math.sin(a))<half and abs(dy*math.cos(a)-dx*math.sin(a))<0.034:
                        top=q[2]+0.01+(o['floor']-0.76)
                        if top<=p[2]+0.003:
                            support=max(support,top)
                elif name in ('long_board','short_board') and abs(p[0]-q[0])<0.16 and abs(p[1]-q[1])<0.045:
                    top=q[2]+0.031
                    if top<=p[2]+0.003:
                        support=max(support,top)
        if p[2]>support+0.00001:
            p[2]+=o['vz']*dt-4.905*dt*dt
            o['vz']-=9.81*dt
        if p[2]<=support:
            p[2]=support
            o['vz']=0.0
            if name=='long_board':
                s['pitch']=0.0

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in ('left','right'):
            h=s['hands'][side]
            h['pose']=list(robot_state[side+'_ee_pose'])
            g=robot_state[side+'_ee_joint_state']
            h['gap']=float(g[0] if isinstance(g,(list,tuple)) else g)
        s['started']=True
    wanted=set(query_steps)
    snapshots={0:copy.deepcopy(s)}
    for k,a in enumerate(actions):
        _advance(s,a)
        if k+1 in wanted:
            snapshots[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]
