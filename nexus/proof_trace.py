"""Strict state-transition replay boundary; verifier implementation is injected.

This module checks continuity and compares independent replay results. It does
not authenticate an executor, audit Lean axioms or grant training permission.
"""
import hashlib
import json
import re


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def verify_trace(trace, replay):
    required={'schema_version','source_commit','environment_sha256','theorem_sha256','family_id','initial_state','steps'}
    if set(trace)!=required or type(trace['schema_version']) is not int or trace['schema_version']!=1:
        raise ValueError('invalid trace schema')
    for key,size in [('source_commit',40),('environment_sha256',64),('theorem_sha256',64)]:
        if not isinstance(trace[key],str) or not re.fullmatch('[0-9a-f]{%d}'%size,trace[key]):raise ValueError('invalid pinned provenance')
    if not isinstance(trace['family_id'],str) or not trace['family_id'] or not isinstance(trace['steps'],list) or not trace['steps']:
        raise ValueError('missing trace identity or steps')
    state=trace['initial_state']; records=[]; terminal=False
    for idx,row in enumerate(trace['steps']):
        if terminal:raise ValueError('transition after terminal state')
        if set(row)!={'before_sha256','action','after_sha256','remaining_goals'} or row['before_sha256']!=digest(state):raise ValueError('discontinuous trace')
        if not isinstance(row['action'],str) or not row['action'] or type(row['remaining_goals']) is not int or row['remaining_goals']<0:raise ValueError('invalid action or goal count')
        # A caller-owned isolated executor must independently perform the action.
        after,goals=replay(state,row['action'])
        if type(goals) is not int or goals<0 or goals!=row['remaining_goals'] or digest(after)!=row['after_sha256']:
            raise ValueError('independent replay mismatch at step %d'%idx)
        records.append({'before':row['before_sha256'],'action':row['action'],'after':row['after_sha256'],'remaining_goals':goals})
        terminal=goals==0;state=after
    return {'trace_sha256':digest(trace),'replay_passed':True,'terminal':terminal,'steps':records,'evidence_scope':'injected_replay_only','training_allowed':False}
