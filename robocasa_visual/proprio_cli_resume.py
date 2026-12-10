"""Experiment-1-only export; selected original definitions retained."""


def audit_events(events):
    filtered=[]
    for e in events:
        item=e.get('item',{})
        if item.get('type')=='error' and item.get('message','').startswith('Under-development features enabled: skip_host_skill_discovery. Under-development features are incomplete and may behave unpredictably.'):
            continue
        filtered.append(e)
    forbidden=[e for e in filtered if e.get('item',{}).get('type') not in (None,'agent_message','reasoning')]
    if forbidden:raise RuntimeError('Native tool activity or unexpected item detected; chain rejected')
