from access_features import extract_features as _source_extract
from feature_core import ABI_FIELDS, OPCODE_FIELDS, SOURCE_FIELDS, abi_features, opcode_features
from behavior_features import FEATURES as BEHAVIOR_FIELDS, behavior_features as _behavior_extract

def source_features(sources):
    
    features, _evidence = _source_extract(sources)
    return features

def abi_feature_vector(abi):
    
    return abi_features(abi)

def bytecode_features(code, prefix=''):
    
    values = opcode_features(code)
    return {prefix + name: value for name, value in values.items()} if prefix else values

def behavior_feature_vector(kind, address, rows):
    
    return _behavior_extract(kind, address, rows)

def combine(*groups):
    out = {}
    for group in groups:
        out.update(group)
    return out

GROUPS = {
    'source': tuple(SOURCE_FIELDS),
    'abi': tuple(ABI_FIELDS),
    'opcode': tuple(OPCODE_FIELDS),
    'behavior': tuple(name for names in BEHAVIOR_FIELDS.values() for name in names),
}
