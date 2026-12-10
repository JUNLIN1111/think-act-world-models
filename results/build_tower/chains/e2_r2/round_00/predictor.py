import math
import copy

def readout(state):
    return {name:list(o['p']) for name,o in state['objects'].items()}

def _dims(name):
    if name=='long_board':
        return [.19,.03,.009]
    if name=='short_board':
        return [.125,.03,.009]
    if name=='brown_block':
        return [.025,.045,.009]
    if name=='green_block':
        return [.026,.024,.019]
    return [.0175,.032,.018]

def _rot(q,v):
    w,x,y,z=q
    a,b,c=v
    tx=2*(y*c-z*b)
    ty=2*(z*a-x*c)
    tz=2*(x*b-y*a)
    return [a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx]

def _local(q,v):
    return _rot([q[0],-q[1],-q[2],-q[3]],v)

def _floor(objects,name,held):
    o=objects[name]
    p=o['p']
    d=_dims(name)
    h=.77+d[2]
    for other,b in objects.items():
        if other==name or other in held:
            continue
        r=b['p']
        e=_dims(other)
        if r[2]>=p[2]-.004:
            continue
        dx=p[0]-r[0]
        dy=p[1]-r[1]
        co=math.cos(b['yaw'])
        si=math.sin(b['yaw'])
        if abs(dx*co+dy*si)<e[0]+d[0]*.65 and abs(dy*co-dx*si)<e[1]+d[1]*.65:
            h=max(h,r[2]+e[2]+d[2])
    return h

def _pick(objects,pose,occupied):
    q=pose[3:7]
    best=''
    score=100.0
    for name,o in objects.items():
        if name in occupied:
            continue
        p=o['p']
        d=_dims(name)
        board=name in ('long_board','short_board')
        reach=.145 if board else .156
        tip=_rot(q,[reach,0.0,0.0])
        dx=pose[0]+tip[0]-p[0]
        dy=pose[1]+tip[1]-p[1]
        dz=pose[2]+tip[2]-p[2]
        co=math.cos(o['yaw'])
        si=math.sin(o['yaw'])
        u=dx*co+dy*si
        v=dy*co-dx*si
        if board:
            if abs(u)>d[0]-.006 or abs(v)>.019 or abs(dz)>.022:
                continue
            cost=abs(v)/.019+abs(u)/d[0]+abs(dz)/.022
        else:
            if abs(u)>.024 or abs(v)>.029 or abs(dz)>.024:
                continue
            cost=abs(u)/.024+abs(v)/.029+abs(dz)/.024
        if cost<score:
            score=cost
            best=name
    return best

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    obj=s['objects']
    hands=s['hands']
    poses={a:list(robot_state[a+'_ee_pose']) for a in ('left','right')}
    wanted=set(query_steps)
    out={}
    if 0 in wanted:
        out[0]=copy.deepcopy(s)
    for k,action in enumerate(actions):
        dt=action.get('dt_s',.04)
        for arm in ('left','right'):
            hand=hands[arm]
            target=action.get(arm+'_ee_pose',poses[arm])
            old=poses[arm]
            pose=[target[i]*.89+old[i]*.11 for i in range(3)]+list(target[3:7])
            poses[arm]=pose
            grip=action[arm+'_ee_joint_state'][0]
            name=hand['held']
            if name and grip>.78:
                hand['held']=''
                obj[name]['vz']=0.0
                name=''
            if not name and grip<.25 and hand['grip']>.70:
                occupied=[h['held'] for h in hands.values()]
                name=_pick(obj,pose,occupied)
                if name:
                    hand['held']=name
                    p=obj[name]['p']
                    delta=[p[i]-pose[i] for i in range(3)]
                    offset=_local(pose[3:7],delta)
                    offset[1]*=.15
                    hand['offset']=offset
            hand['grip']=grip
            if name:
                o=obj[name]
                offset=hand['offset']
                displacement=_rot(pose[3:7],offset)
                p=[pose[i]+displacement[i] for i in range(3)]
                if name in ('long_board','short_board'):
                    axis=_rot(pose[3:7],[1.0,0.0,0.0])
                    lift=max(0.0,min(1.0,(pose[2]-.924)/.10))
                    p[0]+=.005*lift
                    p[2]+=.005*lift
                    p[2]=max(p[2],.77+_dims(name)[2]+abs(axis[0])*.04)
                else:
                    p[2]=max(.77+_dims(name)[2],p[2])
                    o['yaw']*=.8
                o['p']=p
                o['vz']=0.0
        occupied=[h['held'] for h in hands.values()]
        for name,o in obj.items():
            if name in occupied:
                continue
            floor=_floor(obj,name,occupied)
            if o['p'][2]>floor+.0001 or o['vz']<0:
                o['p'][2]+=o['vz']*dt-4.905*dt*dt
                o['vz']-=9.81*dt
                if o['p'][2]<=floor:
                    o['p'][2]=floor
                    o['vz']=0.0
        if k+1 in wanted:
            out[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(out[t]) for t in query_steps]