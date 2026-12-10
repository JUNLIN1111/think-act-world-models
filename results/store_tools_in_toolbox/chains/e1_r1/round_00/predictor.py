import math
import copy

def _rotate(q,v):
    w,x,y,z=q
    a,b,c=v
    u=2*(y*c-z*b)
    t=2*(z*a-x*c)
    s=2*(x*b-y*a)
    return [a+w*u+y*s-z*t,b+w*t+z*u-x*s,c+w*s+x*t-y*u]

def _tip(p):
    r=_rotate(p[3:],[0.165,0,0])
    return [p[i]+r[i] for i in range(3)]

def _joint_delta(j):
    a,b,c,d,e,f=j
    radial=0.28*math.sin(b)+0.23*(math.cos(b-c)-1)+0.08*(math.cos(b-c+d)-1)
    reach=0.11+radial
    return [-math.sin(a)*reach,math.cos(a)*reach-0.11,0.28*(math.cos(b)-1)+0.23*math.sin(b-c)-0.08*math.sin(b-c+d)]

def _target(action,side,robot):
    key=side+'_ee_pose'
    if key in action:
        return action[key]
    base=robot[key]
    jkey=side+'_arm_joint_state'
    begin=_joint_delta(robot[jkey])
    end=_joint_delta(action[jkey])
    return [base[i]+end[i]-begin[i] for i in range(3)]+list(base[3:])

def _track(old,target,dt):
    distance=sum((a-b)**2 for a,b in zip(old[:3],target[:3]))**0.5
    gain=min(0.90,dt*0.85/max(0.00001,distance))
    p=[old[i]+gain*(target[i]-old[i]) for i in range(3)]
    sign=1 if sum(old[i]*target[i] for i in range(3,7))>=0 else -1
    q=[0.25*old[i]+0.75*sign*target[i] for i in range(3,7)]
    norm=sum(a*a for a in q)**0.5
    return p+[a/norm for a in q]

def _arm_step(st,side,action,robot,dt):
    arm=st['arms'][side]
    old=arm['pose']
    pose=_track(old,_target(action,side,robot),dt)
    tip=_tip(pose)
    opening=action[side+'_ee_joint_state'][0]
    held=arm['held']
    if held:
        p=st['objects'][held]
        q=old[3:]
        local=_rotate([q[0],-q[1],-q[2],-q[3]],[p[i]-old[i] for i in range(3)])
        offset=_rotate(pose[3:],local)
        new=[pose[i]+offset[i] for i in range(3)]
        st['vz'][held]=(new[2]-p[2])/dt
        st['objects'][held]=new
        if opening>0.55:
            arm['held']=''
    elif opening<0.4 and arm['opening']>=0.4:
        best=1.0
        for name in st['vz']:
            if any(a['held']==name for a in st['arms'].values()):
                continue
            p=st['objects'][name]
            dx,dy=tip[0]-p[0],tip[1]-p[1]
            angle=st['heading'][name]
            along=dx*math.sin(angle)+dy*math.cos(angle)
            across=dx*math.cos(angle)-dy*math.sin(angle)
            length={'wrench':0.092,'hammer':0.110,'pliers':0.077,'tape_measure':0.030}[name]
            width=0.033 if name=='tape_measure' else 0.023
            score=(across/width)**2+(max(0,abs(along)-length)/0.015)**2+((tip[2]-p[2])/0.031)**2
            if score<best:
                best=score
                arm['held']=name
    arm['opening']=opening
    arm['pose']=pose

def predict(state,robot_state,actions,query_steps):
    st=copy.deepcopy(state)
    snapshots={0:copy.deepcopy(st)}
    if not st['started']:
        for side in st['arms']:
            st['arms'][side]['pose']=list(robot_state[side+'_ee_pose'])
            st['arms'][side]['opening']=robot_state[side+'_ee_joint_state'][0]
        st['started']=True
    wanted=set(query_steps)
    for k,action in enumerate(actions):
        dt=action.get('dt_s',0.04)
        for side in st['arms']:
            _arm_step(st,side,action,robot_state,dt)
        tray=st['objects']['toolbox']
        for name in st['vz']:
            if any(a['held']==name for a in st['arms'].values()):
                continue
            p=st['objects'][name]
            floor=st['table']+{'hammer':0.017,'pliers':0.009,'wrench':0.008,'tape_measure':0.021}[name]
            if abs(p[0]-tray[0])<0.145 and abs(p[1]-tray[1])<0.135:
                floor+=0.023
            velocity=st['vz'][name]
            p[2]=max(floor,p[2]+velocity*dt-4.905*dt*dt)
            st['vz'][name]=velocity-9.81*dt if p[2]>floor else 0.0
        if k+1 in wanted:
            snapshots[k+1]=copy.deepcopy(st)
    return [copy.deepcopy(snapshots[k]) for k in query_steps]

def readout(state):
    return {name:list(p) for name,p in state['objects'].items()}