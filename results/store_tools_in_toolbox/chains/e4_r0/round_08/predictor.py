import math
import copy

def readout(state):
 return {k:list(state['objects'][k]) for k in ('hammer','pliers','tape_measure','wrench','toolbox')}

def _clip(x,a,b):
 return max(a,min(b,x))

def _tip(p):
 w,x,y,z=p[3:7]
 return [p[0]+.162*(1-2*(y*y+z*z)),p[1]+.324*(x*y+w*z),p[2]+.324*(x*z-w*y)]

def _floor(s,k):
 p=s['objects'][k]
 b=s['objects']['toolbox']
 h={'hammer':.014,'pliers':.012,'wrench':.010,'tape_measure':.020}[k]
 dx=abs(p[0]-b[0]); dy=abs(p[1]-b[1])
 if dx<.147 and dy<.134 and p[2]>.785:
  return .75+h+(.054 if dx>.114 or dy>.11 else .036)
 return .75+h

def _grasp(s,arm,t):
 best=10.0
 key=''
 quality=0.0
 for k in ('wrench','hammer','pliers','tape_measure'):
  if any(s['arms'][a]['held']==k for a in ('left','right')): continue
  p=s['objects'][k]
  if abs(t[2]-p[2])>.024: continue
  a=s['heading'][k]
  dx=t[0]-p[0]; dy=t[1]-p[1]
  u=dx*math.cos(a)-dy*math.sin(a)
  v=dx*math.sin(a)+dy*math.cos(a)
  if k=='wrench':
   if abs(u)>.042 or v<-.081 or v>.068: continue
   q=_clip(1-abs(u)/.048,0,1)
   score=abs(u)+.18*abs(v)
  elif k=='hammer':
   if abs(u)>.033 or v<-.105 or v>.085: continue
   q=.65 if v<.015 else .32
   score=abs(u)+.22*abs(v)
  elif k=='pliers':
   if v<-.089 or v>.069 or abs(u)>.067: continue
   if v<-.028:
    gap=abs(abs(u)-.024)
    if gap>.035: continue
    q=.86 if abs(u)>.023 else .28
    score=gap+.012
   else:
    if abs(u)>.045: continue
    q=.34
    score=abs(u)+.01
  else:
   if abs(u)>.031 or abs(v)>.032: continue
   score=abs(u)+abs(v); q=.9
  if score<best:
   best=score; key=k; quality=q
 if not key: return
 p=s['objects'][key]
 if key=='wrench':
  p[0]+=.67*(t[0]-p[0]); s['heading'][key]*=.55
 elif key=='pliers':
  p[0]+=.35*(t[0]-p[0])
 arm['held']=key
 arm['offset']=[p[i]-t[i] for i in range(3)]
 arm['start']=list(t); arm['travel']=0.0; arm['quality']=quality
 s['vz'][key]=0.0

def _move(s,arm,t,old,g):
 k=arm['held']
 if not k: return
 p=s['objects'][k]; off=arm['offset']; start=arm['start']
 dx=t[0]-old[0]; dy=t[1]-old[1]
 arm['travel']+=math.sqrt(dx*dx+dy*dy)
 travel=arm['travel']; lift=max(0.0,t[2]-start[2]); q=arm['quality']
 release=g>.5
 if k=='wrench':
  eccentric=abs(off[1])
  limit=.205 if off[1]<-.009 else .024 if off[1]<.025 else .014
  if q<.45: limit*=.45
  if travel>limit: release=True
  sag=min(lift*.65,eccentric*.85+.004) if eccentric>.016 else min(.008,lift*.12)
  slip=min(.032,max(0.0,off[1])*.78)*min(1.0,lift/.06)
  p[0]=t[0]+off[0]; p[1]=t[1]+off[1]-slip
  p[2]=max(.76,t[2]+off[2]-sag)
 elif k=='pliers':
  if q<.5:
   f=min(1.0,lift/.045)
   p[0]=t[0]+off[0]+.008*f; p[1]=t[1]+off[1]-.046*f
   p[2]=.762+min(.021,lift*.52)
   s['heading'][k]=.62*f
   if lift>.044: release=True
  else:
   f=min(1.0,lift/.13)
   p[0]=t[0]+off[0]*(1-.58*f)
   p[1]=t[1]+off[1]*(1-f)-.017*f
   p[2]=max(.762,t[2]+off[2]-.055*f)
   s['heading'][k]=2.9*f
   if travel>.125 or (lift>.09 and t[2]<old[2]-.002 and travel>.085):
    release=True
    p[0]+=.009; p[1]+=.041; s['heading'][k]=1.72
 else:
  for i in range(3): p[i]=t[i]+off[i]
  if k=='hammer' and (lift>.055 or travel>.045): release=True
 if release:
  arm['held']=''; s['vz'][k]=0.0

def predict(state,robot_state,actions,query_steps):
 s=copy.deepcopy(state)
 if not s['started']:
  for side in ('left','right'):
   arm=s['arms'][side]; arm['pose']=list(robot_state[side+'_ee_pose']); arm['open']=robot_state[side+'_ee_joint_state'][0]
  s['started']=True
 wanted=set(query_steps); result={}
 if 0 in wanted: result[0]=copy.deepcopy(s)
 for n,cmd in enumerate(actions):
  for side in ('left','right'):
   arm=s['arms'][side]; previous=arm['pose']; target=cmd.get(side+'_ee_pose',previous)
   g=cmd[side+'_ee_joint_state']; g=g[0] if isinstance(g,(list,tuple)) else g
   old=_tip(previous); t=_tip(target)
   if arm['held']:
    _move(s,arm,t,old,g)
   elif g<.45 and arm['open']>=.45:
    _grasp(s,arm,t)
   arm['pose']=list(target); arm['open']=g
  dt=cmd.get('dt_s',.04)
  for k in ('wrench','hammer','pliers','tape_measure'):
   if any(s['arms'][a]['held']==k for a in ('left','right')): continue
   p=s['objects'][k]; floor=_floor(s,k)
   if p[2]>floor+.00001 or s['vz'][k]!=0:
    p[2]+=s['vz'][k]*dt-4.905*dt*dt; s['vz'][k]-=9.81*dt
    if p[2]<=floor:
     p[2]=floor; s['vz'][k]=0.0
  if n+1 in wanted: result[n+1]=copy.deepcopy(s)
 return [copy.deepcopy(result[k]) for k in query_steps]