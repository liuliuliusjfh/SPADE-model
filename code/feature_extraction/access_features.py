from collections import Counter
import hashlib
import json
import re

from source_syntax import mask_source, pairs_for, syntax_features

LEXER = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r'[A-Za-z_$][A-Za-z0-9_$]*|0[xX][0-9a-fA-F]+|\d+|'
    r'==|!=|<=|>=|&&|\|\||=>|\+=|-=|\+\+|--|[^\s]', re.S)
IDENTIFIER = re.compile(r'[A-Za-z_$][A-Za-z0-9_$]*\Z')
ATTRIBUTES = {
    'public', 'external', 'internal', 'private', 'pure', 'view', 'payable',
    'constant', 'virtual', 'override', 'returns', 'immutable',
}
AUTH_MODIFIER = re.compile(
    r'^(?:only(?:Owner|Admin|Role|Authorized|Operator|Controller|Governance|Minter|Self|Manager|Keeper)|'
    r'auth(?:orized)?|requiresAuth|restricted)(?:$|[A-Z_])', re.I)
NAME_GROUPS = {
    'ownership': re.compile(r'^(?:transferOwnership|renounceOwnership|acceptOwnership|setOwner|changeOwner)$', re.I),
    'role': re.compile(r'^(?:_?grantRole|_?revokeRole|renounceRole|_?setRoleAdmin|setAdmin|changeAdmin)$', re.I),
    'upgrade': re.compile(r'^(?:_?upgradeTo(?:AndCall)?|_?authorizeUpgrade|setImplementation|setMasterCopy)$', re.I),
    'initializer': re.compile(r'^(?:initialize\w*|reinitialize\w*|init|initWallet)$', re.I),
    'asset': re.compile(r'^(?:withdraw\w*|sweep\w*|rescue\w*|mint\w*|burn\w*)$', re.I),
}
DEFINITIONS = {
    'ac_contract_count': 'Parsed contract, abstract contract, library and interface declarations in the selected source bundle.',
    'ac_function_body_count': 'Function, fallback and receive bodies, excluding constructors, in the selected source bundle.',
    'ac_entry_body_count': 'Public/external named function bodies, fallback and receive bodies. Legacy omitted visibility is public only for pragma <0.5.',
    'ac_unknown_visibility_body_count': 'Function bodies whose omitted visibility cannot be resolved from a legacy pragma.',
    'ac_modifier_definition_count': 'Modifier definitions with bodies.',
    'ac_auth_modifier_definition_count': 'Modifier bodies with caller-condition or conventional authorization-check call markers.',
    'ac_require_call_count': 'require(...) expressions in function and modifier bodies.',
    'ac_assert_call_count': 'assert(...) expressions in function and modifier bodies.',
    'ac_sender_condition_count': 'require/assert/if conditions containing msg.sender or _msgSender() and a comparison operator.',
    'ac_origin_condition_count': 'require/assert/if conditions containing tx.origin and a comparison operator.',
    'ac_has_role_call_count': 'hasRole(...) call syntax in function and modifier bodies.',
    'ac_check_role_call_count': '_checkRole(...) call syntax.',
    'ac_check_owner_call_count': '_checkOwner(...) call syntax.',
    'ac_sender_reference_count': 'msg.sender and _msgSender() references in bodies.',
    'ac_origin_reference_count': 'tx.origin references in bodies.',
    'ac_entry_direct_guard_marker_count': 'Entry bodies containing caller-condition, hasRole, _checkRole or _checkOwner syntax markers.',
    'ac_entry_named_auth_modifier_count': 'Entry bodies with a modifier invocation matching the documented conventional authorization names.',
    'ac_entry_resolved_auth_modifier_count': 'Entry bodies using a uniquely resolved local/inherited modifier whose body has a guard marker.',
    'ac_entry_unresolved_modifier_count': 'Entry bodies with at least one modifier invocation unresolved or ambiguous in this bundle.',
    'ac_entry_guard_marker_count': 'Entry bodies with direct guard markers, resolved guard modifiers or conventional authorization modifier names.',
    'ac_entry_without_guard_marker_count': 'Entry bodies without any of the documented syntax markers. This is not a missing-authorization verdict.',
    'ac_entry_guard_marker_ratio': 'Entry bodies with guard markers divided by entry bodies. Missing when there are no entry bodies.',
    'ac_initializer_modifier_count': 'Function bodies with initializer, reinitializer or onlyInitializing modifier invocations.',
    'ac_initialized_condition_count': 'require/assert/if conditions containing an identifier with initialized in its name.',
    'ac_delegatecall_body_count': 'Function bodies containing delegatecall call syntax, including assembly syntax.',
    'ac_selfdestruct_body_count': 'Function bodies containing selfdestruct(...) or suicide(...).',
    'ac_value_call_body_count': 'Function bodies with transfer/send or low-level call value-option syntax.',
    'ac_sensitive_sink_entry_count': 'Entry bodies containing any of the preceding delegatecall, selfdestruct or value-call markers.',
    'ac_sensitive_sink_entry_without_guard_marker_count': 'Sensitive-sink entry bodies without a documented guard marker. No reachability or exploitability is asserted.',
    'ac_ecrecover_call_count': 'ecrecover(...) call syntax in bodies.',
    'ac_signature_recover_call_count': 'ECDSA.recover/tryRecover and SignatureChecker.isValidSignatureNow call syntax.',
    'ac_typed_data_call_count': '_hashTypedDataV4(...) and hashTypedData(...) call syntax.',
    'ac_signature_body_count': 'Function bodies with signature recovery/verification syntax.',
    'ac_signature_nonce_reference_body_count': 'Signature bodies also referencing nonce/used-message identifier patterns. Co-occurrence is not proof of replay protection.',
    'ac_signature_deadline_reference_body_count': 'Signature bodies also referencing deadline/expiry/expiration identifiers.',
    'ac_owner_identifier_count': 'Body identifiers containing owner, counted as syntax references.',
    'ac_admin_identifier_count': 'Body identifiers containing admin, counted as syntax references.',
    'ac_role_identifier_count': 'Body identifiers containing role, counted as syntax references.',
    'ac_ownership_inheritance_count': 'Declared base names matching Ownable, OwnableUpgradeable or Ownable2Step variants.',
    'ac_role_inheritance_count': 'Declared base names matching AccessControl variants.',
    'ac_initializable_inheritance_count': 'Declared base names matching Initializable.',
    'ac_upgrade_inheritance_count': 'Declared base names matching UUPSUpgradeable or proxy variants.',
}
for _group in NAME_GROUPS:
    DEFINITIONS[f'ac_{_group}_name_body_count'] = f'Function bodies whose names match the documented {_group} name pattern.'
    DEFINITIONS[f'ac_{_group}_name_entry_count'] = f'Entry bodies whose names match the {_group} pattern.'
    DEFINITIONS[f'ac_{_group}_name_entry_without_guard_marker_count'] = f'Matching {_group} entry bodies without a documented guard marker.'

def code_tokens(text):
    
    mask_source(text)
    return [match.group() for match in LEXER.finditer(text)
            if not match.group().startswith(('//', '/*'))]

def token_fingerprint(text):
    payload = json.dumps(code_tokens(text), ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()

def boundary(tokens, pairs, start, end):
    cursor = start
    initialized = False
    while cursor < end:
        token = tokens[cursor]
        initialized |= token == '='
        if token in ('(', '[') or token == '{' and initialized:
            cursor = pairs[cursor] + 1
            continue
        if token in ('{', ';'):
            return cursor
        cursor += 1
    raise ValueError('Incomplete Solidity declaration')

def parse_members(sources):
    contracts = []
    members = []
    for filename, source in sources.items():
        text = source['content']
        masked = mask_source(text)
        matches = list(LEXER.finditer(masked))
        tokens = [match.group() for match in matches]
        pairs = pairs_for(tokens)
        versions = re.findall(r'\bpragma\s+solidity\s+([^;]+);', masked)
        declared_versions = re.findall(r'(\d+)\.(\d+)(?:\.(\d+))?', ' '.join(versions))
        
        legacy = bool(declared_versions) and all(tuple(map(int, value[:2])) < (0, 5)
                                                for value in declared_versions)
        cursor = 0
        while cursor < len(tokens):
            if tokens[cursor] not in ('contract', 'library', 'interface'):
                cursor += 1
                continue
            name = tokens[cursor + 1]
            opening = boundary(tokens, pairs, cursor + 2, len(tokens))
            if tokens[opening] != '{':
                raise ValueError('Contract declaration without a body')
            end = pairs[opening]
            base_tokens = tokens[cursor + 2:opening]
            bases = []
            if 'is' in base_tokens:
                pos = cursor + 2 + base_tokens.index('is') + 1
                while pos < opening:
                    if IDENTIFIER.fullmatch(tokens[pos]):
                        base = tokens[pos]
                        while pos + 2 < opening and tokens[pos + 1] == '.':
                            pos += 2
                            base = tokens[pos]
                        bases.append(base)
                        pos += 1
                        if pos < opening and tokens[pos] == '(':
                            pos = pairs[pos] + 1
                    else:
                        pos += 1
            contract_id = f'{filename}:{name}:{cursor}'
            contracts.append({'id': contract_id, 'name': name, 'bases': bases})
            pos = opening + 1
            while pos < end:
                if tokens[pos] == ';':
                    pos += 1
                    continue
                stop = boundary(tokens, pairs, pos, end)
                close = pairs[stop] if tokens[stop] == '{' else stop
                kind = tokens[pos]
                if kind not in ('function', 'modifier', 'constructor', 'fallback', 'receive'):
                    pos = close + 1
                    continue
                has_name = pos + 1 < stop and bool(IDENTIFIER.fullmatch(tokens[pos + 1]))
                member_name = tokens[pos + 1] if has_name else kind
                params = pos + 2 if has_name else pos + 1
                if kind == 'modifier' and (params >= stop or tokens[params] != '('):
                    attr_pos = params
                elif params < stop and tokens[params] == '(':
                    attr_pos = pairs[params] + 1
                else:
                    raise ValueError('Function-like declaration without parameters')
                attrs = []
                while attr_pos < stop:
                    token = tokens[attr_pos]
                    if token in ('(', '['):
                        attr_pos = pairs[attr_pos] + 1
                        continue
                    attrs.append(token)
                    attr_pos += 1
                if tokens[stop] == ';':
                    pos = close + 1
                    continue
                constructor = kind == 'constructor' or (kind == 'function' and legacy and member_name == name)
                visibility = next((value for value in attrs if value in ('public', 'external', 'internal', 'private')), None)
                if not has_name and kind == 'function':
                    visibility = 'external'  
                if visibility is None and kind == 'function' and legacy:
                    visibility = 'public'
                modifiers = [value for value in attrs if IDENTIFIER.fullmatch(value) and value not in ATTRIBUTES]
                members.append({
                    'file': filename, 'contract_id': contract_id, 'contract': name,
                    'name': member_name, 'kind': kind, 'constructor': constructor,
                    'visibility': visibility, 'modifiers': modifiers,
                    'body': tokens[stop + 1:close],
                    'line': masked.count('\n', 0, matches[pos].start()) + 1,
                    'entry': not constructor and kind != 'modifier' and (
                        kind in ('fallback', 'receive') or visibility in ('public', 'external')),
                })
                pos = close + 1
            cursor = end + 1
    if not contracts:
        raise ValueError('No Solidity contract/library/interface declaration')
    return contracts, members

def body_markers(tokens):
    pairs = pairs_for(tokens)
    conditions = []
    for i, token in enumerate(tokens[:-1]):
        if token in ('require', 'assert', 'if') and tokens[i + 1] == '(':
            conditions.append(tokens[i + 2:pairs[i + 1]])
    joined = ' '.join(tokens)
    sender = lambda value: bool(re.search(r'\bmsg\s*\.\s*sender\b|\b_msgSender\s*\(', value))
    origin = lambda value: bool(re.search(r'\btx\s*\.\s*origin\b', value))
    comparison = lambda value: any(operator in value for operator in ('==', '!=', '<', '>', '<=', '>='))
    result = {
        'require': sum(token == 'require' and tokens[i + 1] == '(' for i, token in enumerate(tokens[:-1])),
        'assert': sum(token == 'assert' and tokens[i + 1] == '(' for i, token in enumerate(tokens[:-1])),
        'sender_condition': sum(sender(' '.join(condition)) and comparison(condition) for condition in conditions),
        'origin_condition': sum(origin(' '.join(condition)) and comparison(condition) for condition in conditions),
        'initialized_condition': sum(any('initialized' in value.lower() for value in condition) for condition in conditions),
        'has_role': len(re.findall(r'\bhasRole\s*\(', joined)),
        'check_role': len(re.findall(r'\b_checkRole\s*\(', joined)),
        'check_owner': len(re.findall(r'\b_checkOwner\s*\(', joined)),
        'sender_reference': len(re.findall(r'\bmsg\s*\.\s*sender\b|\b_msgSender\s*\(', joined)),
        'origin_reference': len(re.findall(r'\btx\s*\.\s*origin\b', joined)),
        'delegatecall': bool(re.search(r'\bdelegatecall\s*[({.]', joined)),
        'selfdestruct': bool(re.search(r'\b(?:selfdestruct|suicide)\s*\(', joined)),
        'value_call': bool(re.search(r'\.\s*(?:transfer|send)\s*\(|\.\s*call\s*\{[^}]*\bvalue\s*:|\.\s*call\s*\.\s*value\s*\(', joined)),
        'ecrecover': len(re.findall(r'\becrecover\s*\(', joined)),
        'signature_recover': len(re.findall(r'\b(?:ECDSA\s*\.\s*(?:recover|tryRecover)|SignatureChecker\s*\.\s*isValidSignatureNow)\s*\(', joined)),
        'typed_data': len(re.findall(r'\b(?:_hashTypedDataV4|hashTypedData)\s*\(', joined)),
        'nonce_reference': any(re.search(r'nonce|used.?message|used.?hash|executed.?hash', value, re.I) for value in tokens),
        'deadline_reference': any(re.search(r'deadline|expir', value, re.I) for value in tokens),
    }
    result['guard'] = any(result[name] for name in ('sender_condition', 'origin_condition', 'has_role', 'check_role', 'check_owner'))
    for name in ('owner', 'admin', 'role'):
        result[name + '_identifier'] = sum(IDENTIFIER.fullmatch(token) is not None and name in token.lower() for token in tokens)
    return result

def access_features(sources):
    contracts, members = parse_members(sources)
    features = dict.fromkeys(DEFINITIONS, 0)
    features['ac_contract_count'] = len(contracts)
    features['ac_modifier_definition_count'] = sum(member['kind'] == 'modifier' for member in members)
    by_name = {}
    for contract in contracts:
        by_name.setdefault(contract['name'], []).append(contract)
    by_id = {contract['id']: contract for contract in contracts}
    modifiers = {(member['contract_id'], member['name']): member
                 for member in members if member['kind'] == 'modifier'}
    for member in members:
        member['markers'] = body_markers(member['body'])
    features['ac_auth_modifier_definition_count'] = sum(member['markers']['guard'] for member in modifiers.values())

    def resolve_modifier(contract_id, name, visited=None):
        visited = set() if visited is None else visited
        if contract_id in visited:
            return []
        visited = visited | {contract_id}
        own = modifiers.get((contract_id, name))
        if own is not None:
            return [own]
        matches = []
        for base in by_id[contract_id]['bases']:
            candidates = by_name.get(base, [])
            if len(candidates) == 1:
                matches.extend(resolve_modifier(candidates[0]['id'], name, visited))
        return list({(match['contract_id'], match['name']): match for match in matches}.values())

    evidence = []
    marker_counts = ('require', 'assert', 'sender_condition', 'origin_condition', 'has_role',
                     'check_role', 'check_owner', 'sender_reference', 'origin_reference',
                     'initialized_condition', 'ecrecover', 'signature_recover', 'typed_data')
    for member in members:
        markers = member['markers']
        for marker in marker_counts:
            suffix = 'count' if marker.endswith(('condition', 'reference')) else 'call_count'
            features[f'ac_{marker}_{suffix}'] += markers[marker]
        for name in ('owner', 'admin', 'role'):
            features[f'ac_{name}_identifier_count'] += markers[name + '_identifier']
        if member['kind'] == 'modifier' or member['constructor']:
            continue
        features['ac_function_body_count'] += 1
        features['ac_unknown_visibility_body_count'] += int(member['visibility'] is None and member['kind'] == 'function')
        features['ac_initializer_modifier_count'] += int(any(value in ('initializer', 'reinitializer', 'onlyInitializing') for value in member['modifiers']))
        for marker in ('delegatecall', 'selfdestruct', 'value_call'):
            features[f'ac_{marker}_body_count'] += int(markers[marker])
        signature = bool(markers['ecrecover'] or markers['signature_recover'])
        features['ac_signature_body_count'] += signature
        features['ac_signature_nonce_reference_body_count'] += signature and markers['nonce_reference']
        features['ac_signature_deadline_reference_body_count'] += signature and markers['deadline_reference']
        named_guard = any(AUTH_MODIFIER.match(value) for value in member['modifiers'])
        resolutions = [resolve_modifier(member['contract_id'], value) for value in member['modifiers']]
        resolved_guard = any(len(values) == 1 and values[0]['markers']['guard'] for values in resolutions)
        unresolved = any(len(values) != 1 for values in resolutions)
        guard = bool(markers['guard'] or named_guard or resolved_guard)
        sink = any(markers[value] for value in ('delegatecall', 'selfdestruct', 'value_call'))
        groups = [name for name, pattern in NAME_GROUPS.items() if pattern.fullmatch(member['name'])]
        for name in groups:
            features[f'ac_{name}_name_body_count'] += 1
        if member['entry']:
            features['ac_entry_body_count'] += 1
            features['ac_entry_direct_guard_marker_count'] += int(markers['guard'])
            features['ac_entry_named_auth_modifier_count'] += named_guard
            features['ac_entry_resolved_auth_modifier_count'] += resolved_guard
            features['ac_entry_unresolved_modifier_count'] += unresolved
            features['ac_entry_guard_marker_count'] += guard
            features['ac_entry_without_guard_marker_count'] += not guard
            features['ac_sensitive_sink_entry_count'] += sink
            features['ac_sensitive_sink_entry_without_guard_marker_count'] += sink and not guard
            for name in groups:
                features[f'ac_{name}_name_entry_count'] += 1
                features[f'ac_{name}_name_entry_without_guard_marker_count'] += not guard
        evidence.append({key: member[key] for key in ('file', 'contract', 'name', 'line', 'visibility', 'entry', 'modifiers')}
                        | {'direct_guard_marker': bool(markers['guard']), 'named_guard_modifier': bool(named_guard),
                           'resolved_guard_modifier': bool(resolved_guard), 'unresolved_modifier': bool(unresolved),
                           'sensitive_sink_marker': bool(sink), 'name_groups': groups})
    count = features['ac_entry_body_count']
    features['ac_entry_guard_marker_ratio'] = features['ac_entry_guard_marker_count'] / count if count else None
    inheritance_patterns = {
        'ownership': r'Ownable(?:2Step)?(?:Upgradeable)?', 'role': r'AccessControl\w*',
        'initializable': r'Initializable', 'upgrade': r'(?:UUPSUpgradeable|\w*Proxy)',
    }
    for group, pattern in inheritance_patterns.items():
        features[f'ac_{group}_inheritance_count'] = sum(bool(re.fullmatch(pattern, base))
                                                       for contract in contracts for base in contract['bases'])
    if set(features) != set(DEFINITIONS):
        raise ValueError('Feature schema mismatch')
    return features, evidence

def extract_features(sources):
    dedicated, evidence = access_features(sources)
    general = syntax_features(sources)
    return {**general, **dedicated}, evidence
