"""Structured output contracts (JSON Schema) for the native Gemini contest pipeline, v0.15.

Each stage gets its own schema; IDs are constrained to the IDs actually sent in the payload.
Other providers receive the same field list in the prompt and are validated in code.
"""
from __future__ import annotations

import json


def contract(stage, user):
    if stage not in ('global', 'individual', 'conflicts', 'critic'):
        return None
    try:
        payload = json.loads(user)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    from .contest_core import CRITERIA, CATS
    string = {'type': 'string'}
    boolean = {'type': 'boolean'}
    enum = lambda values: {'type': 'string', 'enum': list(values)}
    array = lambda item: {'type': 'array', 'items': item}
    obj = lambda props, required=None: {'type': 'object', 'properties': props,
                                         'required': list(props) if required is None else required}

    def finding(ids):
        ev = obj({'id': enum(ids), 'quote': string, 'explains': string})
        absence = obj({'missing': string, 'search_terms': array(string), 'why_needed': string})
        return obj({'ids': {**array(enum(ids)), 'minItems': 1}, 'category': enum(sorted(CATS)),
                    'severity': enum(['critical', 'major', 'minor']), 'kind': enum(['defect', 'candidate', 'recommendation', 'question']),
                    'title': string, 'description': string, 'question': string, 'evidence': {**array(ev), 'minItems': 1},
                    'absence': absence},
                   ['ids', 'category', 'severity', 'kind', 'title', 'description', 'question', 'evidence'])

    if stage == 'global' and isinstance(payload.get('registry'), list):
        ids = [r['id'] for r in payload['registry']]
        return array(finding(ids)) if ids else None
    if stage == 'individual' and isinstance(payload.get('requirements'), list):
        ids = [r['id'] for r in payload['requirements']]
        if not ids:
            return None
        if payload.get('mode') == 'findings_only':
            return obj({'findings': array(finding(ids))})
        verdict = obj({'id': enum(ids), 'testability': enum(['testable', 'needs_clarification']), 'reason': string,
                       'criteria': obj({k: enum(['ok', 'defect', 'unknown', 'na']) for k in CRITERIA}),
                       'acceptance': obj({'given': string, 'when': string, 'then': string})},
                      ['id', 'testability', 'reason', 'criteria'])
        return obj({'verdicts': {**array(verdict), 'minItems': len(ids), 'maxItems': len(ids)}, 'findings': array(finding(ids))})
    if stage == 'conflicts' and isinstance(payload.get('pairs'), list):
        pairs = [p['pair'] for p in payload['pairs']]
        ids = sorted(payload.get('requirements') or {p[k] for p in payload['pairs'] for k in ('a', 'b')})
        if not pairs:
            return None
        item = obj({'pair': enum(pairs), 'conflict': boolean, 'type': string, 'exception_declared': boolean,
                    'sides': array(obj({'id': enum(ids), 'quote': string})), 'explanation': string, 'question': string,
                    'severity': enum(['critical', 'major', 'minor'])}, ['pair', 'conflict', 'exception_declared'])
        return {**array(item), 'minItems': len(pairs), 'maxItems': len(pairs)}
    if stage == 'critic' and isinstance(payload.get('issues'), list):
        ids = [i['issue_id'] for i in payload['issues']]
        if not ids:
            return None
        side = obj({'id': string, 'quote': string, 'outcome': string})
        analysis = obj({'rule_a': side, 'rule_b': side, 'shared_scope': boolean, 'scenario': string, 'compatible': boolean,
                        'resolution': obj({'kind': enum(['exception', 'scope', 'precedence', 'none']), 'quote': string})})
        props = {'issue_id': enum(ids), 'verdict': enum(['confirmed', 'rejected', 'needs_review', 'insufficient_context', 'duplicate']),
                    'evidence_valid': boolean, 'semantic_claim_valid': boolean, 'context_checked': boolean,
                    'contradicting_requirement_ids': array(string), 'duplicate_of': string,
                    'exception_explicit': boolean, 'exception_quote': string, 'scope_differs': boolean, 'scope_quote': string,
                    'precedence_defined': boolean, 'both_satisfiable': boolean, 'customer_decision_needed': boolean,
                    'severity_recommendation': enum(['critical', 'major', 'minor']), 'severity_reason': string,
                    'explanation': string, 'required_clarification': string}
        required = list(props)
        if any(i.get('category') in ('contradiction', 'interface_semantics', 'unresolved_rule_precedence') for i in payload['issues']):
            props['conflict_analysis'] = analysis   # optional per item: only conflicts need it
        item = obj(props, required)
        return {**array(item), 'minItems': len(ids), 'maxItems': len(ids)}
    return None
