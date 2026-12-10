"""Strict offline audit of CLI lifecycle and exact final response provenance."""
import json
from proprio_cli_resume import audit_events


def validate_success(log,result_text):
    events=[json.loads(line) for line in log.splitlines() if line.strip()]
    allowed={'thread.started','turn.started','item.started','item.updated','item.completed','turn.completed','error'}
    for event in events:
        if not isinstance(event,dict) or event.get('type') not in allowed:raise ValueError('Unknown lifecycle event')
        if event['type']=='error' and not event.get('message','').startswith('Reconnecting...'):
            raise ValueError('Unexpected outer error')
    audit_events(events)
    if sum(e['type']=='turn.completed' for e in events)!=1:raise ValueError('Exactly one completed turn required')
    messages=[e['item']['text'] for e in events if e['type']=='item.completed' and e.get('item',{}).get('type')=='agent_message']
    if not messages or messages[-1].strip()!=result_text.strip():raise ValueError('Final answer differs from event log')
    return events
