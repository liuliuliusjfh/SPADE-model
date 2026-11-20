from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import math
import re
import subprocess

SCHEMA_VERSION = '3.2.2'
ADDRESS_RE = re.compile(r'0x[0-9a-f]{40}')
ABI_FIELDS = [
    'NoOfFunctions', 'NoOfInputs', 'NoOfOutputs', 'NoOfConstantFunctions',
    'NoPayableFunctions', 'NoOfUniqueInputTypes', 'NoOfUniqueOutputTypes',
    'NoOfEvent', 'FallbackExists', 'ConstructorExists', 'ReceiveExists',
    'avg_FunctionNameLength', 'max_InputsOutputs', 'avg_InputsOutputs',
    'avg_ConstantPerFunction', 'avg_PayablePerFunction',
]
SOURCE_FIELDS = [
    'Lines', 'NonEmptyLines', 'nSLOC', 'Comment_Lines', 'Complexity',
    'LogicContracts', 'Contracts', 'Libraries', 'Interfaces', 'Abstract',
    'Public_Func', 'Payable_Func', 'External_Func', 'Internal_Func',
    'Private_Func', 'Pure_Func', 'View_Func', 'StateVars_Total',
    'Public_StateVars', 'Experimental', 'Funds', 'Assembly', 'SelfDestruct',
    'TransferETH', 'LowLevelCall', 'DelegateCall', 'Create2', 'HashFunc',
    'ECRecover', 'TryCatch', 'Unchecked',
]
LIBRARY_FIELDS = ['Library', 'NoOfExternalLib', 'HasLinkedLibraries']

EVM = {
    0x00:'STOP', 0x01:'ADD', 0x02:'MUL', 0x03:'SUB', 0x04:'DIV', 0x05:'SDIV',
    0x06:'MOD', 0x07:'SMOD', 0x08:'ADDMOD', 0x09:'MULMOD', 0x0a:'EXP', 0x0b:'SIGNEXTEND',
    0x10:'LT', 0x11:'GT', 0x12:'SLT', 0x13:'SGT', 0x14:'EQ', 0x15:'ISZERO',
    0x16:'AND', 0x17:'OR', 0x18:'XOR', 0x19:'NOT', 0x1a:'BYTE',
    0x1b:'SHL', 0x1c:'SHR', 0x1d:'SAR', 0x1e:'CLZ', 0x20:'KECCAK256',
    0x30:'ADDRESS', 0x31:'BALANCE', 0x32:'ORIGIN', 0x33:'CALLER', 0x34:'CALLVALUE',
    0x35:'CALLDATALOAD', 0x36:'CALLDATASIZE', 0x37:'CALLDATACOPY', 0x38:'CODESIZE',
    0x39:'CODECOPY', 0x3a:'GASPRICE', 0x3b:'EXTCODESIZE', 0x3c:'EXTCODECOPY',
    0x3d:'RETURNDATASIZE', 0x3e:'RETURNDATACOPY', 0x3f:'EXTCODEHASH',
    0x40:'BLOCKHASH', 0x41:'COINBASE', 0x42:'TIMESTAMP', 0x43:'NUMBER',
    0x44:'DIFFICULTY_PREVRANDAO', 0x45:'GASLIMIT', 0x46:'CHAINID',
    0x47:'SELFBALANCE', 0x48:'BASEFEE', 0x49:'BLOBHASH', 0x4a:'BLOBBASEFEE',
    0x50:'POP', 0x51:'MLOAD', 0x52:'MSTORE', 0x53:'MSTORE8', 0x54:'SLOAD',
    0x55:'SSTORE', 0x56:'JUMP', 0x57:'JUMPI', 0x58:'PC', 0x59:'MSIZE',
    0x5a:'GAS', 0x5b:'JUMPDEST', 0x5c:'TLOAD', 0x5d:'TSTORE', 0x5e:'MCOPY',
    0x5f:'PUSH0', 0xf0:'CREATE', 0xf1:'CALL', 0xf2:'CALLCODE', 0xf3:'RETURN',
    0xf4:'DELEGATECALL', 0xf5:'CREATE2', 0xfa:'STATICCALL', 0xfd:'REVERT',
    0xfe:'INVALID', 0xff:'SELFDESTRUCT',
}
EVM.update({0x5f+i:f'PUSH{i}' for i in range(1,33)})
EVM.update({0x7f+i:f'DUP{i}' for i in range(1,17)})
EVM.update({0x8f+i:f'SWAP{i}' for i in range(1,17)})
EVM.update({0xa0+i:f'LOG{i}' for i in range(5)})
OPCODE_NAMES = tuple(EVM[k] for k in sorted(EVM)) + ('UNKNOWN',)
OPCODE_CATEGORIES = ('Arith','Bitwise','Block','Compare','Dup','Env','Keccak',
                     'Log','Push','Stack','Stop','Swap','Sys','Unknown')
OPCODE_FIELDS = ['bytecodeLen','opcodeTextLength','noOfOpcodes',
                 'noOfUniqueOpcodes','mostFrequentOpcode','uniqueOpcodesRatio']
OPCODE_FIELDS += [c+'_count' for c in OPCODE_CATEGORIES]
OPCODE_FIELDS += ['d_'+op for op in OPCODE_NAMES]

def normalize_address(value):
    value = str(value).strip().lower()
    if not ADDRESS_RE.fullmatch(value):
        raise ValueError('Invalid contract address: '+value[:50])
    return value

def missing(fields):
    return dict.fromkeys(fields)

def abi_features(value):
    
    if isinstance(value,str):
        value = json.loads(value)
    if not isinstance(value,list) or any(not isinstance(e,dict) for e in value):
        raise ValueError('ABI must be a JSON array of objects')
    for e in value:
        if not isinstance(e.get('type'),str):
            raise ValueError('ABI entry lacks type')
    functions = [e for e in value if e['type']=='function']
    for f in functions:
        if not isinstance(f.get('name'),str):
            raise ValueError('ABI function lacks name')
        for k in ('inputs','outputs'):
            if not isinstance(f.get(k,[]),list) or any(
                not isinstance(p,dict) or not isinstance(p.get('type'),str)
                for p in f.get(k,[])
            ):
                raise ValueError('Malformed ABI '+k)
    n=len(functions)
    inputs=sum(len(f.get('inputs',[])) for f in functions)
    outputs=sum(len(f.get('outputs',[])) for f in functions)
    
    constant=sum(f.get('stateMutability') in ('pure','view') if 'stateMutability' in f
                 else f.get('constant') is True for f in functions)
    payable=sum(f.get('stateMutability')=='payable' if 'stateMutability' in f
                else f.get('payable') is True for f in functions)
    return dict(zip(ABI_FIELDS,[
        n, inputs, outputs, constant, payable,
        len({p['type'] for f in functions for p in f.get('inputs',[])}),
        len({p['type'] for f in functions for p in f.get('outputs',[])}),
        sum(e['type']=='event' for e in value),
        int(any(e['type']=='fallback' for e in value)),
        int(any(e['type']=='constructor' for e in value)),
        int(any(e['type']=='receive' for e in value)),
        sum(len(f['name']) for f in functions)/n if n else 0,
        max((len(f.get('inputs',[]))+len(f.get('outputs',[])) for f in functions),default=0),
        (inputs+outputs)/n if n else 0, constant/n if n else 0, payable/n if n else 0,
    ]))

def unpack_source(text,filename='Contract.sol',language='Solidity'):
    stripped=text.strip()
    if stripped.startswith('{{') and stripped.endswith('}}'):
        stripped=stripped[1:-1]
    if stripped.startswith('{'):
        doc=json.loads(stripped)  
        if doc.get('language',language)!=language:
            raise ValueError('Source language conflicts with compiler metadata')
        source_format='standard_json'
        if 'sources' not in doc and doc and all(isinstance(v,dict) and isinstance(v.get('content'),str) for v in doc.values()):

            sources=doc
            settings={}
            source_format='multi_file_defaults'
        else:
            sources=doc.get('sources')
            settings=doc.get('settings',{})
        if not isinstance(sources,dict) or not sources:
            raise ValueError('Missing source files in JSON')
        if any(not isinstance(v,dict) or not isinstance(v.get('content'),str) for v in sources.values()):
            raise ValueError('Every source file needs literal content')
        sources={k:{'content':v['content']} for k,v in sources.items()}
        if not isinstance(settings,dict):
            raise ValueError('settings must be an object')
        return sources,settings,source_format
    if not text.strip():
        raise ValueError('Empty source')
    return {filename:{'content':text}}, {}, 'plain_source_defaults'

def library_features(settings,source_format):
    if source_format!='standard_json':

        return {'Library':0,'NoOfExternalLib':None,'HasLinkedLibraries':0},'unknown_plain_source'
    libraries=settings.get('libraries',{})
    if not isinstance(libraries,dict):
        raise ValueError('libraries must be a nested JSON object')
    n=0
    for file_libs in libraries.values():
        if not isinstance(file_libs,dict):
            raise ValueError('libraries[file] must be an object')
        for address in file_libs.values():
            normalize_address(address)
            n+=1
    return {'Library':int(n>0),
            'NoOfExternalLib':n,'HasLinkedLibraries':int(n>0)},'ok'

def line_metrics(text):
    
    clean=list(text); commented=set(); i=0; line=0
    while i<len(text):
        if text[i] in ('"',"'"):
            quote=text[i]; i+=1
            while i<len(text):
                if text[i]=='\\':
                    if i+1<len(text) and text[i+1]=='\n': line+=1
                    i+=2
                elif text[i]==quote: i+=1; break
                else:
                    if text[i]=='\n': line+=1
                    i+=1
        elif text.startswith('//',i):
            commented.add(line)
            while i<len(text) and text[i]!='\n': clean[i]=' '; i+=1
        elif text.startswith('/*',i):
            commented.add(line); clean[i]=clean[i+1]=' '; i+=2
            while i<len(text):
                if text.startswith('*/',i):
                    clean[i]=clean[i+1]=' '; i+=2; break
                if text[i]=='\n': line+=1; commented.add(line)
                else: clean[i]=' '
                i+=1
        else:
            if text[i]=='\n': line+=1
            i+=1
    lines=text.splitlines()
    return {'Lines':len(lines),'NonEmptyLines':sum(bool(l.strip()) for l in lines),
            'nSLOC':sum(bool(l.strip()) for l in ''.join(clean).splitlines()),
            'Comment_Lines':sum(i<len(lines) for i in commented)}

def walk(value):
    if isinstance(value,dict):
        yield value
        for child in value.values(): yield from walk(child)
    elif isinstance(value,list):
        for child in value: yield from walk(child)

def normalize_legacy_ast(node,parent_kind=None,parent_name=None):
    
    kind=node.get('name')
    attrs=deepcopy(node.get('attributes',{}))
    result={'nodeType':kind,**attrs,'legacy_ast':True}
    for key in ('id','src'):
        if key in node: result[key]=node[key]
    if 'type' in attrs: result['typeDescriptions']={'typeString':attrs['type']}
    if kind=='Identifier': result['name']=attrs.get('value',attrs.get('name'))
    if kind=='MemberAccess': result['memberName']=attrs.get('member_name',attrs.get('memberName'))
    if kind=='ContractDefinition': result['contractKind']='library' if attrs.get('isLibrary') else 'contract'
    if kind=='VariableDeclaration': result['stateVariable']=parent_kind=='ContractDefinition'
    children=[normalize_legacy_ast(c,kind,attrs.get('name')) for c in node.get('children',[])]
    if kind in ('SourceUnit','ContractDefinition'):
        result['nodes']=children
    elif kind=='Block':
        result['statements']=children
    elif kind in ('FunctionDefinition','ModifierDefinition'):
        bodies=[c for c in children if c['nodeType']=='Block']
        result['body']=bodies[0] if bodies else None
        result['children']=[c for c in children if c['nodeType']!='Block']
        if kind=='FunctionDefinition':
            result['kind']='constructor' if attrs.get('name')==parent_name else 'function' if attrs.get('name') else 'fallback'
            result['stateMutability']='payable' if attrs.get('payable') else 'view' if attrs.get('constant') else 'nonpayable'
    elif kind=='MemberAccess':
        result['expression']=children[0] if children else {}
        result['children']=children[1:]
    else:
        result['children']=children
    return result

def ast_features(source_asts,sources):
    
    nodes=[n for ast in source_asts.values() for n in walk(ast)]
    if any(ast.get('nodeType')!='SourceUnit' for ast in source_asts.values()):
        raise ValueError('Compact Solidity AST is required')
    contracts=[n for n in nodes if n.get('nodeType')=='ContractDefinition']

    by_id={n['id']:n for n in nodes if isinstance(n.get('id'),int) and 'nodeType' in n}
    functions=[n for n in nodes if n.get('nodeType')=='FunctionDefinition']
    normal=[n for n in functions if n.get('kind') not in ('constructor','fallback','receive')
            and not n.get('isConstructor') and n.get('name')]
    variables=[n for n in nodes if n.get('nodeType')=='VariableDeclaration' and n.get('stateVariable')]
    result=missing(SOURCE_FIELDS)
    for k in ('Lines','NonEmptyLines','nSLOC','Comment_Lines'):
        result[k]=sum(line_metrics(v['content'])[k] for v in sources.values())
    result.update(Contracts=sum(n.get('contractKind')=='contract' for n in contracts),
                  Libraries=sum(n.get('contractKind')=='library' for n in contracts),
                  Interfaces=sum(n.get('contractKind')=='interface' for n in contracts),
                  Abstract=sum(n.get('contractKind')=='contract' and
                               (n.get('abstract',False) or not n.get('fullyImplemented',True)) for n in contracts),
                  StateVars_Total=len(variables),
                  Public_StateVars=sum(n.get('visibility')=='public' for n in variables))
    for field,attr,value in [('Public_Func','visibility','public'),('External_Func','visibility','external'),
                             ('Internal_Func','visibility','internal'),('Private_Func','visibility','private'),
                             ('Pure_Func','stateMutability','pure'),('View_Func','stateMutability','view'),
                             ('Payable_Func','stateMutability','payable')]:
        result[field]=sum(n.get(attr)==value for n in normal)
    result['LogicContracts']=sum(
        n.get('contractKind')=='contract' and not n.get('abstract',False) and n.get('fullyImplemented',True)
        and any(f.get('nodeType')=='FunctionDefinition' and f.get('body',{})
                and f['body'].get('statements')
                for parent in n.get('linearizedBaseContracts',[n['id']])
                for f in by_id.get(parent,{}).get('nodes',[]))
        for n in contracts)

    complexity=0
    for function in [n for n in nodes if n.get('nodeType') in ('FunctionDefinition','ModifierDefinition')]:
        if function.get('body') is None: continue
        complexity+=1
        for n in walk(function['body']):
            kind=n.get('nodeType')
            if kind in ('IfStatement','ForStatement','WhileStatement','DoWhileStatement','Conditional'):
                complexity+=1
            elif kind=='BinaryOperation' and n.get('operator') in ('&&','||'): complexity+=1
            elif kind=='TryStatement': complexity+=max(len(n.get('clauses',[]))-1,0)
    result['Complexity']=complexity
    result['Experimental']=int(any(n.get('nodeType')=='PragmaDirective' and
                                   n.get('literals',[])[:1]==['experimental'] for n in nodes))
    result['Assembly']=int(any(n.get('nodeType')=='InlineAssembly' for n in nodes))
    result['TryCatch']=int(any(n.get('nodeType')=='TryStatement' for n in nodes))
    result['Unchecked']=int(any(n.get('nodeType')=='UncheckedBlock' for n in nodes))
    flags={k:0 for k in ['Funds','SelfDestruct','TransferETH','LowLevelCall','DelegateCall','Create2','HashFunc','ECRecover']}
    legacy_assembly=any(n.get('nodeType')=='InlineAssembly' and not isinstance(n.get('AST'),dict) for n in nodes)
    declared_function_names={n.get('name') for n in functions}
    uncertain=set()
    for n in nodes:
        kind=n.get('nodeType')
        if kind=='MemberAccess':
            member=n.get('memberName'); t=n.get('typeDescriptions',{}).get('typeIdentifier','')
            if member=='balance' and n.get('expression',{}).get('typeDescriptions',{}).get('typeString') in ('address','address payable'):
                flags['Funds']=1
            address_member=n.get('expression',{}).get('typeDescriptions',{}).get('typeString') in ('address','address payable')
            if member in ('transfer','send') and (t.startswith(('t_function_transfer_','t_function_send_')) or n.get('legacy_ast') and address_member):
                flags['TransferETH']=flags['Funds']=1
            if member in ('call','delegatecall','staticcall','callcode') and (t.startswith('t_function_bare') or n.get('legacy_ast') and address_member):
                flags['LowLevelCall']=1
                if member=='delegatecall': flags['DelegateCall']=1
            if member=='value' and t.startswith('t_function_setvalue'):
                flags['Funds']=flags['TransferETH']=1
            receiver=n.get('expression',{})
            if member=='value' and n.get('legacy_ast') and receiver.get('memberName') in ('call','callcode'):
                if receiver.get('expression',{}).get('typeDescriptions',{}).get('typeString')=='address':
                    flags['Funds']=flags['TransferETH']=1
        elif kind=='Identifier' and n.get('referencedDeclaration') not in by_id:
            name=n.get('name')
            if n.get('legacy_ast'):
                if not n.get('typeDescriptions',{}).get('typeString','').startswith('function '): continue
                if name in declared_function_names:
                    for key,names in [('HashFunc',('keccak256','sha256','ripemd160','sha3')),
                                      ('ECRecover',('ecrecover',)),('SelfDestruct',('selfdestruct','suicide'))]:
                        if name in names: uncertain.add(key)
                        if key=='SelfDestruct' and name in names: uncertain.add('Funds')
                    continue
            if name in ('selfdestruct','suicide'): flags['SelfDestruct']=flags['Funds']=1
            if name in ('keccak256','sha256','ripemd160','sha3'): flags['HashFunc']=1
            if name=='ecrecover': flags['ECRecover']=1
        elif kind=='FunctionCallOptions':
            if 'value' in n.get('names',[]):
                flags['Funds']=1
                expression=n.get('expression',{})
                if expression.get('nodeType')=='MemberAccess' and expression.get('memberName') in ('call','callcode'):
                    flags['TransferETH']=1
            if 'salt' in n.get('names',[]) and n.get('expression',{}).get('nodeType')=='NewExpression': flags['Create2']=1
        elif kind=='YulFunctionCall':
            name=n.get('functionName',{}).get('name')
            if name in ('call','callcode','delegatecall','staticcall'): flags['LowLevelCall']=1
            if name=='delegatecall': flags['DelegateCall']=1
            if name=='create2': flags['Create2']=1
            if name=='selfdestruct': flags['SelfDestruct']=flags['Funds']=1
            if name in ('balance','selfbalance','call','callcode','create','create2'): flags['Funds']=1
            if name in ('call','callcode'):
                args=n.get('arguments',[])
                if len(args)>2 and not (args[2].get('nodeType')=='YulLiteral' and args[2].get('value') in ('0','0x0','0x00')):
                    flags['TransferETH']=1
            if name=='keccak256': flags['HashFunc']=1
    
    result.update({k:(None if (legacy_assembly or k in uncertain) and not v else v) for k,v in flags.items()})
    return result

@lru_cache(maxsize=256)
def executable_version(executable):
    proc=subprocess.run([str(executable),'--version'],capture_output=True,text=True,encoding='utf-8',timeout=15)
    match=re.search(r'Version:\s*(\d+\.\d+\.\d+)(?:\+commit\.([0-9a-f]+))?',proc.stdout)
    if proc.returncode or not match: raise RuntimeError('Cannot verify compiler executable version')
    return match[1],match[2]

def compile_sources(sources,settings,version,solc_root,timeout=120):
    m=re.fullmatch(r'v?(\d+\.\d+\.\d+)(?:\+.*)?',str(version))
    if not m: raise ValueError('Unsupported or missing compiler version')
    executable=Path(solc_root)/('solc-v'+m[1])/'solc.exe'
    if not executable.is_file(): raise FileNotFoundError('Exact compiler unavailable: '+m[1])
    actual,commit=executable_version(executable)
    required_commit=re.search(r'\+commit\.([0-9a-f]+)',str(version))

    normalized_commit=required_commit[1].zfill(8) if required_commit else None
    if actual!=m[1] or required_commit and commit!=normalized_commit:
        raise ValueError('Compiler binary version/commit does not match source metadata')
    
    settings=deepcopy(settings)
    ast_outputs=['ast','legacyAST'] if tuple(map(int,m[1].split('.')))<(0,4,12) else ['ast']
    settings['outputSelection']={'*':{'':ast_outputs,'*':['evm.deployedBytecode.object']}}
    payload={'language':'Solidity','sources':sources,'settings':settings}
    def invoke():
        proc=subprocess.run([str(executable),'--standard-json'],input=json.dumps(payload,ensure_ascii=False),
                            capture_output=True,text=True,encoding='utf-8',timeout=timeout)
        if proc.returncode: raise RuntimeError('solc process failed: '+str(proc.returncode))
        try: return json.loads(proc.stdout)
        except json.JSONDecodeError as e: raise RuntimeError('solc did not return JSON') from e
    
    settings['outputSelection']={'*':{'':ast_outputs}}
    ast_output=invoke()
    ast_errors=[e for e in ast_output.get('errors',[]) if e.get('severity')=='error']
    if ast_errors: raise ValueError('; '.join(e.get('formattedMessage',e.get('message','')) for e in ast_errors)[:2000])
    settings['outputSelection']={'*':{'':ast_outputs,'*':['evm.deployedBytecode.object']}}
    try: output=invoke()
    except (RuntimeError,subprocess.TimeoutExpired) as e:
        output=ast_output
        bytecode_error=str(e)[:1000]
    else: bytecode_error=None
    errors=[e for e in output.get('errors',[]) if e.get('severity')=='error']
    if errors:
        bytecode_error='; '.join(e.get('message','') for e in errors)[:1000]
        output=ast_output
    asts={k:v['ast'] if 'ast' in v else normalize_legacy_ast(v['legacyAST'])
          for k,v in ast_output.get('sources',{}).items() if 'ast' in v or 'legacyAST' in v}
    if set(asts)!=set(sources): raise ValueError('Compiler did not produce complete compact ASTs')
    return output,asts,bytecode_error

def select_runtime(output,contract_name):
    candidates=[]
    for filename,contracts in output.get('contracts',{}).items():
        for name,info in contracts.items():
            obj=info.get('evm',{}).get('deployedBytecode',{}).get('object')
            if obj: candidates.append((filename,name,obj))
    if ':' in contract_name:
        file,name=contract_name.rsplit(':',1)
        candidates=[c for c in candidates if c[:2]==(file,name)]
    elif contract_name:
        candidates=[c for c in candidates if c[1]==contract_name]
    if len(candidates)!=1:
        raise ValueError('Target runtime unavailable or ambiguous: '+contract_name)
    filename,name,obj=candidates[0]
    if not re.fullmatch(r'(?:[0-9a-fA-F]{2})+',obj):
        raise ValueError('Runtime contains unresolved library links or invalid hex')
    return '0x'+obj,filename+':'+name

def decode_bytecode(value):
    if not isinstance(value,str) or not re.fullmatch(r'0x(?:[0-9a-fA-F]{2})*',value):
        raise ValueError('Bytecode must be even-length hexadecimal with 0x prefix')
    data=bytes.fromhex(value[2:]); ops=[]; i=0
    while i<len(data):
        byte=data[i]; ops.append(EVM.get(byte,'UNKNOWN')); i+=1
        if 0x60<=byte<=0x7f:
            width=byte-0x5f
            if i+width>len(data):
                
                i=len(data)
            else: i+=width
    return data,ops

def category(op):
    if op=='UNKNOWN': return 'Unknown'
    if op.startswith('PUSH'): return 'Push'
    if op.startswith('DUP'): return 'Dup'
    if op.startswith('SWAP'): return 'Swap'
    if op.startswith('LOG'): return 'Log'
    byte=next(k for k,v in EVM.items() if v==op)
    if byte==0: return 'Stop'
    if byte<=0x0b: return 'Arith'
    if byte<=0x15: return 'Compare'
    if byte<=0x1f: return 'Bitwise'
    if byte==0x20: return 'Keccak'
    if byte<=0x3f: return 'Env'
    if byte<=0x4a: return 'Block'
    if byte<=0x5e: return 'Stack'
    return 'Sys'

def opcode_features(runtime):
    data,ops=decode_bytecode(runtime); cnt=Counter(ops); n=len(ops)
    result={'bytecodeLen':len(data),'opcodeTextLength':len(' '.join(ops)),
            'noOfOpcodes':n,'noOfUniqueOpcodes':len(cnt),
            'mostFrequentOpcode':min(cnt,key=lambda op:(-cnt[op],op)) if n else None,
            'uniqueOpcodesRatio':len(cnt)/n if n else 0}
    result.update({c+'_count':sum(v for op,v in cnt.items() if category(op)==c) for c in OPCODE_CATEGORIES})
    result.update({'d_'+op:cnt[op]/n if n else 0 for op in OPCODE_NAMES})
    return result

FEATURE_FIELDS = ABI_FIELDS+LIBRARY_FIELDS+SOURCE_FIELDS+OPCODE_FIELDS
if len(FEATURE_FIELDS)!=len(set(FEATURE_FIELDS)):
    raise RuntimeError('Duplicate field definition')
