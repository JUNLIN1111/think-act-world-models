import math
import copy

def _rot(p):
 w,x,y,z=p[3:7]
 n=max(1e-12,w*w+x*x+y*y+z*z)
 a=2.0/n
 return [[1-a*(y*y+z*z),a*(x*y-w*z),a*(x*z+w*y)],[a*(x*y+w*z),1-a*(x*x+z*z),a*(y*z-w*x)],[a*(x*z-w*y),a*(y*z+w*x),1-a*(x*x+y*y)]]

def _mul(r,v):
 return [sum(r[i][j]*v[j] for j in range(3)) for i in range(3)]

def _local(r,v):
 return [sum(r[j][i]*v[j] for j in range(3)) for i in range(3)]

def _size(k):
 if k=='long_board': return [.19,.033,.0075]
 if k=='short_board': return [.122,.033,.0075]
 if k=='brown_block': return [.046,.025,.0075]
 if k=='green_block': return [.027,.025,.018]
 return [.018,.032,.018]

def _extent(k,o):
 a,b,h=_size(k)
 c=abs(math.cos(o[3])); s=abs(math.sin(o[3]))
 return [a*c+b*s,a*s+b*c,h]

def _pick(objects,p,r,busy):
 best=''; score=100.0
 if r[2][0]>-.8: return best
 for k in objects:
  if k in busy: continue
  o=objects[k]; a,b,h=_size(k)
  dx=o[0]-p[0]; dy=o[1]-p[1]
  dz=p[2]-o[2]
  if dz<.125 or dz>.178: continue
  across=abs(dx*r[0][1]+dy*r[1][1]); along=abs(dx*r[0][2]+dy*r[1][2])
  c=math.cos(o[3]); s=math.sin(o[3])
  width=a*abs(c*r[0][1]+s*r[1][1])+b*abs(-s*r[0][1]+c*r[1][1])
  length=a*abs(c*r[0][2]+s*r[1][2])+b*abs(-s*r[0][2]+c*r[1][2])
  if width>.049 or across>max(.012,.049-width) or along>length+.005: continue
  cost=across*2+along*.65+abs(dz-(.146 if h<.01 else .156))
  if cost<score:
   score=cost; best=k
 return best

def _overlap(k,o,j,q):
 a,b,h=_size(k); u,v,t=_size(j)
 dx=q[0]-o[0]; dy=q[1]-o[1]
 for angle in (o[3],q[3]):
  c=math.cos(angle); s=math.sin(angle)
  ca=abs(math.cos(o[3]-angle)); sa=abs(math.sin(o[3]-angle))
  cb=abs(math.cos(q[3]-angle)); sb=abs(math.sin(q[3]-angle))
  if abs(dx*c+dy*s)>=a*ca+b*sa+u*cb+v*sb-.003: return False
  if abs(-dx*s+dy*c)>=a*sa+b*ca+u*sb+v*cb-.003: return False
 return True

def _support(objects,k,busy):
 o=objects[k]; a,b,h=_extent(k,o); floor=.77+h
 for j in objects:
  if j==k or j in busy: continue
  q=objects[j]; u,v,t=_extent(j,q)
  if q[2]+t>o[2]-h+.006: continue
  if abs(q[0]-o[0])<a+u and abs(q[1]-o[1])<b+v and _overlap(k,o,j,q):
   floor=max(floor,q[2]+t+h)
 return floor

def _joint_pose(side,j,old):
 a,b,c,d,e,f=j
 base=-.29953 if side=='left' else .30047
 phi=b-c-d
 radial=.245*math.sin(b)+.235*math.cos(b-c)-.235+.08+.08*math.cos(phi)
 z=.9215+.245*(math.cos(b)-1)+.235*math.sin(b-c)+.16*math.sin(phi)
 yaw=math.pi/2+a-f
 cy=math.cos(yaw/2); sy=math.sin(yaw/2); cp=math.cos(phi/2); sp=math.sin(phi/2)
 return [base-radial*math.sin(a),-.5123+radial*math.cos(a),z,cy*cp,-sy*sp,cy*sp,sy*cp]

def _track(old,target):
 p=[old[i]+.91*(target[i]-old[i]) for i in range(3)]
 sign=1.0 if sum(old[i]*target[i] for i in range(3,7))>=0 else -1.0
 q=[.09*old[i]+.91*sign*target[i] for i in range(3,7)]
 n=max(1e-12,math.sqrt(sum(x*x for x in q)))
 return p+[x/n for x in q]

def predict(state,robot_state,actions,query_steps):
 s=copy.deepcopy(state); objects=s['objects']; hands=s['hands']
 if not s['started']:
  for side in hands:
   hands[side]['pose']=list(robot_state[side+'_ee_pose'])
   hands[side]['grip']=robot_state[side+'_ee_joint_state'][0]
  s['started']=True
 wanted=set(query_steps); snapshots={0:copy.deepcopy(s)}
 for step,cmd in enumerate(actions):
  dt=cmd.get('dt_s',.04)
  for side in ['right','left']:
   hand=hands[side]; old=hand['pose']; key=side+'_ee_pose'
   if key in cmd: target=list(cmd[key])
   else: target=_joint_pose(side,cmd[side+'_arm_joint_state'],old)
   p=_track(old,target)
   r=_rot(p); grip=cmd[side+'_ee_joint_state'][0]; held=hand['held']
   if held and grip>.76:
    hand['held']=''; held=''
    hand['offset']=[0.0,0.0,0.0]
   if not held and grip<.36 and hand['grip']>.55:
    busy=[hands[t]['held'] for t in hands]
    held=_pick(objects,p,r,busy)
    if held:
     o=objects[held]; off=_local(r,[o[i]-p[i] for i in range(3)])
     off[1]*=.08
     if held[:5]=='white':
      off[2]*=.75
      o[3]=math.atan2(r[1][1],r[0][1])%math.pi
      if o[3]>math.pi/2: o[3]-=math.pi
     hand['offset']=off; hand['held']=held
   if held:
    o=objects[held]; delta=_mul(r,hand['offset'])
    for i in range(3): o[i]=p[i]+delta[i]
    o[2]=max(.77+_size(held)[2],o[2]); o[4]=0.0
   hand['pose']=p; hand['grip']=grip
  busy=[hands[t]['held'] for t in hands]
  for k in objects:
   if k in busy: continue
   o=objects[k]; floor=_support(objects,k,busy)
   if o[2]>floor+.00001:
    o[2]+=o[4]*dt-4.905*dt*dt; o[4]-=9.81*dt
   if o[2]<=floor+.00001:
    o[2]=floor; o[4]=0.0
  if step+1 in wanted: snapshots[step+1]=copy.deepcopy(s)
 return [copy.deepcopy(snapshots[k]) for k in query_steps]

def readout(state):
 return {k:list(state['objects'][k][:3]) for k in state['objects']}