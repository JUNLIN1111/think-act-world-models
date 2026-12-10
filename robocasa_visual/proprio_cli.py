"""Experiment-1-only export; selected original definitions retained."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

MODELS={'sol':'gpt-6.2-sol','astra':'gpt-6.2-astra','terra':'gpt-6.1-terra','luna':'gpt-5.6-luna'}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def envelope(prompt,schema):
    return prompt+'\nReturn one JSON object conforming to this JSON schema:\n'+json.dumps(schema)


def command(executable,model,cwd,schema,result,images):
    cmd=[executable,'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check',
         '--sandbox','read-only','-c','features.shell_tool=false','-c','features.apps=false',
         '-c','web_search="disabled"','-c','model_reasoning_effort="low"',
         '-c','features.multi_agent=false','-c','features.browser_use=false',
         '-c','features.computer_use=false','-c','features.view_image=false',
         '-c','features.multi_agent_v2=false','-c','features.image_generation=false',
         '-c','features.skill_search=false','-c','features.workspace_dependencies=false',
         '-c','features.sleep_tool=false',
         '-c','features.skip_host_skill_discovery=true','-c','features.unbounded_connection_retries=false',
         '--json','--output-schema',str(Path(schema).resolve()),'--output-last-message',str(Path(result).resolve()),
         '--cd',str(Path(cwd).resolve()),'--model',model]
    for p in images:cmd+=['--image',str(Path(p).resolve())]
    return cmd+['-']


def audit_events(events):
    forbidden=[e for e in events if e.get('item',{}).get('type') not in (None,'agent_message','reasoning')]
    if forbidden:raise RuntimeError('Native tool activity detected; chain rejected')


def model_config(model):
    return {'model':model,'transport':'Codex CLI, signed-in account','reasoning_effort':'low','native_tools':False}


class CliClient:
    def __init__(self,root,provider,timeout=480):
        self.root=Path(root).resolve();self.config=model_config(MODELS[provider]);self.timeout=timeout
        self.executable=shutil.which('codex')
        if not self.executable:raise RuntimeError('Codex CLI missing')
        self.clean_cwd=self.root/'empty_workdir';self.clean_cwd.mkdir(parents=True)

    def call(self,label,prompt,schema,images=()):
        folder=self.root/'calls'/label;folder.mkdir(parents=True,exist_ok=False)
        full_prompt=envelope(prompt,schema)
        (folder/'prompt.txt').write_text(full_prompt,encoding='utf-8');write(folder/'schema.json',schema)
        cmd=command(self.executable,self.config['model'],self.clean_cwd,folder/'schema.json',folder/'result.json',images)
        record={'requested_model':self.config['model'],'prompt':full_prompt,
                'images':[{'path':str(Path(p).resolve()),'sha256':sha(p)} for p in images],
                'command':cmd,'native_tools':False,'reasoning_effort':'low',
                'output_token_cap':None,'outer_transport_attempts':1,'timeout_seconds':self.timeout}
        record['request_sha256']=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
        write(folder/'request.json',record)
        print('[CLI]',self.config['model'],label,len(images),'RGB images',flush=True)
        start=time.monotonic()
        try:
            proc=subprocess.run(cmd,input=full_prompt,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            for name,value in [('events.jsonl',exc.stdout),('stderr.txt',exc.stderr)]:
                if isinstance(value,bytes):value=value.decode('utf-8',errors='replace')
                (folder/name).write_text(value or '',encoding='utf-8')
            write(folder/'error.json',{'kind':'timeout','seconds':self.timeout})
            raise RuntimeError('CLI timeout; no automatic successful-answer resampling') from None
        (folder/'events.jsonl').write_text(proc.stdout,encoding='utf-8')
        (folder/'stderr.txt').write_text(proc.stderr,encoding='utf-8')
        events=[]
        for line in proc.stdout.splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
        audit_events(events)
        usage=[e['usage'] for e in events if e.get('type')=='turn.completed' and 'usage' in e]
        write(folder/'metadata.json',{'requested_model':self.config['model'],'resolved_checkpoint':None,
             'request_sha256':record['request_sha256'],'usage':usage,'seconds':time.monotonic()-start,
             'returncode':proc.returncode,'tool_activity':False,'transport':'CLI','reasoning_effort':'low',
             'completed_turns':sum(e.get('type')=='turn.completed' for e in events)})
        if proc.returncode or not (folder/'result.json').exists():raise RuntimeError('CLI failed; see archived events/stderr')
        result=read(folder/'result.json')
        if not isinstance(result,dict):raise ValueError('Response must be a JSON object')
        print('[CLI done]',self.config['model'],label,round(time.monotonic()-start,1),'seconds',flush=True)
        return result
