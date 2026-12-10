import math
import copy

def _size(k):
    if k=='long_board': return [.19,.032,.008]
    if k=='short_board': return [.122,.032,.008]
    if k=='brown_block': return [.026,.047,.008]
    if k=='green_block': return [.025,.025,.02]
    return [.019,.032,.02]

def _rot(q,v):
    w,x,y,z=q
    a,b,c=v
    i=2*(y*c-z*b)
    j=2*(z*a-x*c)
    k=2*(x*b-y*a)
    return [a+w*i+y*k-z*j,b+w*j+z*i-x*k,c+w*k+x*j-y*i]

def _inv(q):
    return [q[0],-q[1],-q[2],-q[3]]

def _relative(q,r,v):
    return _rot(q,_rot(_inv(r),v))

def _extent(k,o):
    a,b,c=_size(k)
    co=abs(math.cos(o['yaw']))
    si=abs(math.sin(o['yaw']))
    cp=abs(math.cos(o['pitch']))
    sp=abs(math.sin(o['pitch']))
    return [co*(a*cp+c*sp)+si*b,si*(a*cp+c*sp)+co*b,a*sp+c*cp]

def _support(k,objects,held):
    o=objects[k]
    p=o['p']
    e=_extent(k,o)
    floor=.763
    for j in objects:
        if j==k or j in held: continue
        other=objects[j]
        b=other['p']
        f=_extent(j,other)
        if b[2]>=p[2]-.003: continue
        if abs(p[0]-b[0])<e[0]+f[0]-.004 and abs(p[1]-b[1])<e[1]+f[1]-.004:
            top=b[2]+f[2]
            if top<=p[2]-e[2]+.026: floor=max(floor,top)
    return floor+e[2]

def _candidate(objects,occupied,pose):
    q=pose[3:7]
    axis=_rot(q,[1.,0.,0.])
    if axis[2]>-.75: return ''
    best=100.
    chosen=''
    for k in objects:
        if k in occupied: continue
        o=objects[k]
        p=o['p']
        a,b,c=_size(k)
        reach=.153 if 'board' in k else .161
        tip=[pose[i]+axis[i]*reach for i in range(3)]
        dx=tip[0]-p[0]
        dy=tip[1]-p[1]
        dz=tip[2]-p[2]
        co=math.cos(o['yaw'])
        si=math.sin(o['yaw'])
        u=abs(dx*co+dy*si)
        v=abs(dy*co-dx*si)
        if 'board' in k:
            if u>a-.008 or v>.023 or abs(dz)>.024: continue
        else:
            if u>.026 or v>b+.005 or abs(dz)>.032: continue
        score=(u/(a+.01))**2+(v/(b+.01))**2+(dz/.025)**2
        if score<best:
            chosen=k
            best=score
    return chosen

def _opening(value):
    if isinstance(value,(list,tuple)): return float(value[0])
    return float(value)

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    objects=s['objects']
    hands=s['hands']
    poses={}
    for side in ['left','right']:
        poses[side]=list(robot_state[side+'_ee_pose'])
    wanted=set(query_steps)
    saved={}
    if 0 in wanted: saved[0]=copy.deepcopy(s)
    for step,cmd in enumerate(actions):
        dt=cmd.get('dt_s',.04)
        occupied=set([hands[t]['held'] for t in hands if hands[t]['held']])
        for side in ['left','right']:
            h=hands[side]
            target=cmd.get(side+'_ee_pose',poses[side])
            old=poses[side]
            pose=[.86*target[i]+.14*old[i] for i in range(3)]+list(target[3:7])
            poses[side]=pose
            g=_opening(cmd.get(side+'_ee_joint_state',[h['opening']]))
            q=pose[3:7]
            if h['held'] and g>.77:
                k=h['held']
                occupied.discard(k)
                h['held']=''
                h['age']=0
                objects[k]['vz']=min(.12,max(-.25,objects[k]['vz']))
            if not h['held'] and g<.32 and h['opening']>.45:
                k=_candidate(objects,occupied,pose)
                if k:
                    o=objects[k]
                    h['held']=k
                    occupied.add(k)
                    h['offset']=[o['p'][i]-pose[i] for i in range(3)]
                    h['q']=list(q)
                    h['yaw']=o['yaw']
                    h['pitch']=o['pitch']
                    h['age']=0
            h['opening']=g
            k=h['held']
            if k:
                o=objects[k]
                h['age']+=1
                offset=_relative(q,h['q'],h['offset'])
                p=[pose[i]+offset[i] for i in range(3)]
                direction=_relative(q,h['q'],[math.cos(h['yaw']),math.sin(h['yaw']),0.])
                o['yaw']=math.atan2(direction[1],direction[0])
                o['pitch']=h['pitch']+math.asin(max(-1.,min(1.,direction[2])))
                if 'board' in k:
                    lift=max(0.,min(1.,(p[2]-.771)/.105))
                    sag=.47*lift*min(1.,h['age']/17.)
                    if k=='short_board': sag*=.55
                    o['pitch']+=sag
                    p[0]+=.005*lift*math.cos(o['yaw'])
                    p[1]+=.005*lift*math.sin(o['yaw'])
                    p[2]-=.002*lift
                else:
                    blend=min(1.,h['age']/5.)
                    p[0]-=h['offset'][0]*blend*.85
                    p[1]-=h['offset'][1]*blend*.35
                    o['yaw']-=h['yaw']*.8*blend
                p[2]=max(.763+_extent(k,o)[2],p[2])
                o['vz']=(p[2]-o['p'][2])/dt
                o['p']=p
        for k in objects:
            if k in occupied: continue
            o=objects[k]
            bottom=_support(k,objects,occupied)
            if o['p'][2]<=bottom+.0003 and o['vz']<=0.:
                o['p'][2]=bottom
                o['vz']=0.
                o['pitch']*=.55
            else:
                v=o['vz']
                o['p'][2]+=v*dt-4.905*dt*dt
                o['vz']=v-9.81*dt
                if o['p'][2]<bottom:
                    o['p'][2]=bottom
                    o['vz']=0.
                    o['pitch']*=.55
        if step+1 in wanted: saved[step+1]=copy.deepcopy(s)
    return [copy.deepcopy(saved[k]) for k in query_steps]

def readout(state):
    return {k:list(state['objects'][k]['p']) for k in state['objects']}
