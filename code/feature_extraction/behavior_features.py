from collections import Counter
from statistics import mean

FEATURES = {
    'normal': ('normal_in_count', 'normal_out_count', 'normal_in_status_known', 'normal_in_failed_count',
               'normal_in_failure_rate', 'normal_in_distinct_callers', 'normal_in_top_caller_share',
               'normal_in_distinct_selectors', 'normal_in_active_days', 'normal_in_value_sum_wei',
               'normal_in_gas_used_mean'),
    'internal': ('indexed_internal_in_count', 'indexed_internal_out_count',
                 'indexed_internal_in_distinct_senders', 'indexed_internal_in_distinct_transactions',
                 'indexed_internal_in_status_known', 'indexed_internal_in_error_count'),
    'logs': ('emitted_log_count', 'emitted_distinct_event_signatures', 'emitted_distinct_log_transactions'),
    'trace': ('trace_in_calls', 'trace_out_calls', 'trace_in_distinct_callers',
              'trace_in_distinct_transactions', 'trace_in_error_count', 'trace_in_delegatecall_count'),
}

def uint(value):
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str):
        if value.startswith('0x') and value[2:]:
            return int(value, 16)
        if value.isdecimal():
            return int(value)
    raise ValueError('Invalid integer in provider response')

def counts_by_status(rows):
    values = []
    for row in rows:
        states = {row.get('isError'), '0' if row.get('txreceipt_status') == '1' else
                  '1' if row.get('txreceipt_status') == '0' else None}
        known = states & {'0', '1'}
        if len(known) == 1:
            values.append(int(known.pop()))
    return len(values), sum(values)

def behavior_features(kind, address, rows):
    
    if kind == 'logs':
        topics = {row['topics'][0] for row in rows if row.get('topics')}
        values = len(rows), len(topics), len({row['transactionHash'].lower() for row in rows})
    else:
        incoming = [r for r in rows if (r.get('to') or '').lower() == address]
        outgoing = [r for r in rows if (r.get('from') or '').lower() == address]
        callers = Counter(r['from'].lower() for r in incoming if r.get('from'))
        known, errors = counts_by_status(incoming)
        if kind == 'internal':
            values = (len(incoming), len(outgoing), len(callers), len({r['hash'].lower() for r in incoming}),
                      known, errors if known == len(incoming) else None)
        else:
            n = len(incoming)
            selectors = {(r.get('input') or '')[:10].lower() for r in incoming if len(r.get('input') or '') >= 10}
            gas = [uint(r['gasUsed']) for r in incoming if r.get('gasUsed') not in ('', None)]
            amounts = [uint(r['value']) for r in incoming if r.get('value') not in ('', None)]
            values = (n, len(outgoing), known, errors if known == n else None,
                      errors / n if n and known == n else None, len(callers),
                      max(callers.values()) / n if n and sum(callers.values()) == n else None,
                      len(selectors), len({uint(r['timeStamp']) // 86400 for r in incoming}),
                      sum(amounts) if len(amounts) == n else None,
                      mean(gas) if n and len(gas) == n else None)
    return dict(zip(FEATURES[kind], values))
