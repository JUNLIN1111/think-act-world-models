import math
import copy

def readout(state):
    return {key:list(value[:3]) for key,value in state['objects'].items()}

def _shape(key):
    if key=='long_board':
        return [.19,.03,.008]
    if key=='short_board':
        return [.12,.03,.008]
    if key=='brown_block':
        return [.025,.045,.008]
    if key=='green_block':
        return [.026,.025,.020]
    return [.018,.032,.020]

def _axis(p):
    w,x,y,z=p[3:7]
    return [1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]

def _jaw(p):
    w,x,y,z=p[3:7]
    return [2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)]

def _point(p,d):
    a=_axis(p)
    return [p[i]+d*a[i] for i in range(3)]

def _grasp(s,side,p):
    a=_axis(p)
    if a[2]>-.86:
        return ''
    j=_jaw(p)
    best=''
    score=100.0
    for key,o in s['objects'].items():
        if any(h['held']==key for h in s['hands'].values()):
            continue
        board=key in ('long_board','short_board')
        d=.156 if board else .164
        q=_point(p,d)
        dx=o[0]-q[0]
        dy=o[1]-q[1]
        dz=o[2]-q[2]
        cross=abs(dx*j[0]+dy*j[1])
        along=abs(dx*j[1]-dy*j[0])
        if board:
            if abs(j[1])<.8 or cross>.016 or along>_shape(key)[0]-.018 or abs(dz)>.019:
                continue
        else:
            if cross>.030 or along>.033 or abs(dz)>.023:
                continue
            if key=='brown_block' and dz<-.010:
                continue
            if key=='green_block' and cross>.015:
                continue
        cost=cross*2+along+abs(dz)
        if cost<score:
            score=cost
            best=key
    return best

def _support(s,key):
    o=s['objects'][key]
    sh=_shape(key)
    floor=.760+sh[2]
    for other,b in s['objects'].items():
        if other==key or b[2]>=o[2]-.003:
            continue
        if any(h['held']==other for h in s['hands'].values()):
            continue
        bs=_shape(other)
        c=math.cos(b[3])
        t=math.sin(b[3])
        dx=o[0]-b[0]
        dy=o[1]-b[1]
        if abs(c*dx+t*dy)<bs[0]+sh[0]*.55 and abs(c*dy-t*dx)<bs[1]+sh[1]*.55:
            floor=max(floor,b[2]+bs[2]+sh[2])
    return floor

def _update_hand(s,side,p,g):
    h=s['hands'][side]
    old=h['pose']
    key=h['held']
    if key and g>.78:
        h['held']=''
        s['objects'][key][4]=min(0.0,(p[2]-old[2])/.04)
        key=''
    if not key and g<.23 and h['opening']>.35:
        key=_grasp(s,side,p)
        if key:
            h['held']=key
            o=s['objects'][key]
            board=key in ('long_board','short_board')
            d=.156 if board else .164
            q=_point(p,d)
            j=_jaw(p)
            dx=o[0]-q[0]
            dy=o[1]-q[1]
            e=dx*j[0]+dy*j[1]
            h['offset']=[dx-e*j[0]*.96,dy-e*j[1]*.96,o[2]-q[2]]
            if not board:
                h['offset'][0]*=.35
                h['offset'][1]*=.74
                o[3]*=.15
    if key:
        o=s['objects'][key]
        board=key in ('long_board','short_board')
        off=h['offset']
        if board:
            a=_axis(p)
            tilt=math.atan2(-a[0],max(.001,-a[2]))
            lift=max(0.0,min(1.0,(p[2]-.924)/.105))
            target=lift*(.49-tilt*.79)
            if key=='long_board':
                s['board_pitch']+=.32*(target-s['board_pitch'])
            pitch=s['board_pitch'] if key=='long_board' else 0.0
            q=_point(p,.133)
            o[0]=q[0]+off[0]+.006*math.sin(pitch)
            o[1]=q[1]+off[1]
            o[2]=max(.760+_shape(key)[2]+_shape(key)[0]*abs(math.sin(pitch)),q[2]+off[2]-.023*(1-lift)-.012*lift)
            o[3]=math.atan2(-_jaw(p)[0],_jaw(p)[1])
        else:
            q=_point(p,.164)
            o[0]=q[0]+off[0]
            o[1]=q[1]+off[1]
            o[2]=max(.760+_shape(key)[2],q[2]+off[2])
        o[4]=0.0
    h['pose']=list(p)
    h['opening']=g

def _joint_pose(side,j,robot_state):
    base=-.3 if side=='left' else .3
    a,b,c,d,e,f=j
    r=.26*math.sin(b)+.24*math.sin(b-c)+.098*math.cos(b-c-d)
    height=.9215+.26*(math.cos(b)-1)+.24*(1-math.cos(b-c))-.098*math.sin(b-c-d)
    theta=b-c-d
    yaw=1.57079632679+a-f
    cy=math.cos(yaw/2)
    sy=math.sin(yaw/2)
    cp=math.cos(theta/2)
    sp=math.sin(theta/2)
    return [base-.0001-r*math.sin(a),-.4503+r*math.cos(a),height,cy*cp,-sy*sp,cy*sp,sy*cp]

def predict(state,robot_state,actions,query_steps):
    s=copy.deepcopy(state)
    if not s['started']:
        for side in ('left','right'):
            h=s['hands'][side]
            h['pose']=list(robot_state[side+'_ee_pose'])
            h['opening']=robot_state[side+'_ee_joint_state'][0]
        s['started']=True
    wanted=set(query_steps)
    result={0:copy.deepcopy(s)}
    for k,cmd in enumerate(actions):
        dt=cmd.get('dt_s',.04)
        for side in ('right','left'):
            h=s['hands'][side]
            if side+'_ee_pose' in cmd:
                target=cmd[side+'_ee_pose']
            else:
                target=_joint_pose(side,cmd[side+'_arm_joint_state'],robot_state)
            old=h['pose']
            p=[old[i]+.88*(target[i]-old[i]) for i in range(3)]+list(target[3:7])
            g=cmd[side+'_ee_joint_state'][0]
            _update_hand(s,side,p,g)
        held=[h['held'] for h in s['hands'].values()]
        for key,o in s['objects'].items():
            if key in held:
                continue
            floor=_support(s,key)
            if key=='long_board':
                s['board_pitch']*=.75
                floor=max(floor,.768+.19*abs(math.sin(s['board_pitch'])))
            if o[2]>floor+.00001 or o[4]<0:
                o[2]+=o[4]*dt-4.905*dt*dt
                o[4]-=9.81*dt
                if o[2]<=floor:
                    o[2]=floor
                    o[4]=0.0
        if k+1 in wanted:
            result[k+1]=copy.deepcopy(s)
    return [copy.deepcopy(result[k]) for k in query_steps]
