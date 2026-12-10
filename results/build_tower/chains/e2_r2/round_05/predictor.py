import math
import copy

def readout(state):
    return {name:list(o['p']) for name,o in state['objects'].items()}

def _dims(name):
    if name=='long_board':
        return [.19,.032,.008]
    if name=='short_board':
        return [.1225,.032,.008]
    if name=='brown_block':
        return [.025,.045,.008]
    if name=='green_block':
        return [.027,.025,.019]
    return [.019,.032,.019]

def _rot(q,v):
    w,x,y,z=q
    a,b,c=v
    tx=2*(y*c-z*b)
    ty=2*(z*a-x*c)
    tz=2*(x*b-y*a)
    return [a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx]

def _local(q,v):
    return _rot([q[0],-q[1],-q[2],-q[3]],v)

def _board(name):
    return name in ('long_board','short_board')

def _height(name,o):
    d=_dims(name)
    return d[2]*abs(math.cos(o['pitch']))+d[0]*abs(math.sin(o['pitch']))

def _floor(objects,name,held):
    o=objects[name]
    p=o['p']
    d=_dims(name)
    h=.765+_height(name,o)
    for other,b in objects.items():
        if other==name or other in held:
            continue
        r=b['p']
        if r[2]>=p[2]-.004:
            continue
        e=_dims(other)
        dx=p[0]-r[0]
        dy=p[1]-r[1]
        co=math.cos(b['yaw'])
        si=math.sin(b['yaw'])
        u=dx*co+dy*si
        v=dy*co-dx*si
        a=o['yaw']-b['yaw']
        du=abs(math.cos(a))*d[0]+abs(math.sin(a))*d[1]
        dv=abs(math.sin(a))*d[0]+abs(math.cos(a))*d[1]
        if abs(u)<e[0]+du*.75 and abs(v)<e[1]+dv*.75:
            h=max(h,r[2]+_height(other,b)+_height(name,o))
    return h

def _pick(objects,pose,occupied):
    q=pose[3:7]
    best=''
    score=100.0
    jaw=_rot(q,[0.0,1.0,0.0])
    for name,o in objects.items():
        if name in occupied:
            continue
        p=o['p']
        d=_dims(name)
        board=_board(name)
        reach=.151 if board else .160
        tip=_rot(q,[reach,0.0,0.0])
        dx=pose[0]+tip[0]-p[0]
        dy=pose[1]+tip[1]-p[1]
        dz=pose[2]+tip[2]-p[2]
        co=math.cos(o['yaw'])
        si=math.sin(o['yaw'])
        u=dx*co+dy*si
        v=dy*co-dx*si
        across=abs(jaw[0]*co+jaw[1]*si)
        if board:
            if abs(u)>d[0]-.006 or abs(v)>.019 or abs(dz)>.022 or across>.35:
                continue
            cost=abs(v)/.019+abs(u)/d[0]+abs(dz)/.022
        else:
            if abs(u)>.023 or abs(v)>.028 or abs(dz)>.024:
                continue
            if name!='green_block' and across<.68:
                continue
            cost=abs(u)/.023+abs(v)/.028+abs(dz)/.024
        if cost<score:
            score=cost
            best=name
    return best

def _track(old,target):
    p=[.88*target[i]+.12*old[i] for i in range(3)]
    sign=1.0
    if sum(old[i]*target[i] for i in range(3,7))<0:
        sign=-1.0
    q=[.94*target[i]*sign+.06*old[i] for i in range(3,7)]
    norm=max(1e-12,sum(x*x for x in q)**.5)
    return p+[x/norm for x in q]

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    obj=s['objects']
    hands=s['hands']
    if not s['started']:
        for arm in ('left','right'):
            hands[arm]['pose']=list(robot_state[arm+'_ee_pose'])
            hands[arm]['grip']=robot_state[arm+'_ee_joint_state'][0]
        s['started']=True
    wanted=set(query_steps)
    out={}
    if 0 in wanted:
        out[0]=copy.deepcopy(state)
    for k,action in enumerate(actions):
        dt=action.get('dt_s',.04)
        for arm in ('left','right'):
            hand=hands[arm]
            old=hand['pose']
            target=action.get(arm+'_ee_pose',old)
            pose=_track(old,target)
            hand['pose']=pose
            grip=action[arm+'_ee_joint_state'][0]
            name=hand['held']
            if name and grip>.78:
                hand['held']=''
                obj[name]['vz']=max(-.35,min(.35,(pose[2]-old[2])/dt))
                name=''
            if not name and grip<.25 and hand['grip']>.70:
                occupied=[h['held'] for h in hands.values()]
                name=_pick(obj,pose,occupied)
                if name:
                    hand['held']=name
                    p=obj[name]['p']
                    delta=[p[i]-pose[i] for i in range(3)]
                    offset=_local(pose[3:7],delta)
                    offset[1]*=.12
                    hand['offset']=offset
            hand['grip']=grip
            if name:
                o=obj[name]
                displacement=_rot(pose[3:7],hand['offset'])
                p=[pose[i]+displacement[i] for i in range(3)]
                if _board(name):
                    axis=_rot(pose[3:7],[1.0,0.0,0.0])
                    lift=max(0.0,min(1.0,(pose[2]-.924)/.105))
                    angle=math.atan2(-axis[0],-axis[2])
                    sag=.48 if name=='long_board' else .18
                    desired=angle-sag*lift
                    o['pitch']+=.32*(desired-o['pitch'])
                    p[0]-=.003*lift
                    p[2]+=.003*lift
                    p[2]=max(p[2],.765+_height(name,o))
                else:
                    if arm=='left':
                        extension=max(0.0,min(1.0,(pose[0]-.025)/.055))
                        high=max(0.0,min(1.0,(pose[2]-.96)/.08))
                        strain=extension*high
                        p[0]-=.009*strain
                        p[1]+=.005*strain
                        p[2]-=.015*strain
                    p[2]=max(.765+_dims(name)[2],p[2])
                    o['yaw']*=.75
                o['p']=p
                o['vz']=0.0
        occupied=[h['held'] for h in hands.values()]
        for name,o in obj.items():
            if name in occupied:
                continue
            if abs(o['pitch'])>.00001:
                o['pitch']*=.65
            floor=_floor(obj,name,occupied)
            if o['p'][2]>floor+.0001 or o['vz']<0:
                o['p'][2]+=o['vz']*dt-4.905*dt*dt
                o['vz']-=9.81*dt
                if o['p'][2]<=floor:
                    o['p'][2]=floor
                    o['vz']=0.0
            elif o['p'][2]<.765+_height(name,o):
                o['p'][2]=.765+_height(name,o)
                o['vz']=0.0
        if k+1 in wanted:
            out[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(out[t]) for t in query_steps]