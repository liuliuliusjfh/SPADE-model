import re
from feature_core import SOURCE_FIELDS, line_metrics

RENAMES={'Complexity':'SyntaxComplexity','LogicContracts':'ContractsWithBodySyntax',
         'Abstract':'AbstractDeclared','TransferETH':'TransferOrSendSyntax'}
RENAMES.update({name:name+'Syntax' for name in ('Funds','SelfDestruct','LowLevelCall',
                'DelegateCall','Create2','HashFunc','ECRecover')})
SYNTAX_FIELDS=[RENAMES.get(name,name) for name in SOURCE_FIELDS]
TOKEN=re.compile(r'[A-Za-z_$][A-Za-z0-9_$]*|\d+|&&|\|\||=>|[^\s]')

CORRECTED_FLAG_PATTERNS={
    'Assembly':re.compile(r'\bassembly\s*(?:\([^)]*\)\s*)?\{'),
    'DelegateCallSyntax':re.compile(r'\bdelegatecall\s*\(|\.\s*delegatecall\s*[{.]'),
}

def corrected_flags(masked):
    return {name:int(bool(pattern.search(masked)))
            for name,pattern in CORRECTED_FLAG_PATTERNS.items()}

def mask_source(text):
    
    out=list(text); i=0
    while i<len(text):
        if text.startswith('//',i):
            end=text.find('\n',i); end=len(text) if end<0 else end
        elif text.startswith('/*',i):
            end=text.find('*/',i+2)
            if end<0: raise ValueError('Unterminated block comment')
            end+=2
        elif text[i] in ('"',"'"):
            quote=text[i]; end=i+1
            while end<len(text):
                if text[end]=='\\': end+=2
                elif text[end]==quote: end+=1; break
                else: end+=1
            else: raise ValueError('Unterminated string literal')
        else: i+=1; continue
        for j in range(i,min(end,len(text))):
            if text[j] not in ('\n','\r'): out[j]=' '
        i=end
    return ''.join(out)

def pairs_for(tokens):
    pairs={}; stack=[]; closing={')':'(',']':'[','}':'{'}
    for i,token in enumerate(tokens):
        if token in ('(','[','{'): stack.append((token,i))
        elif token in closing:
            if not stack or stack[-1][0]!=closing[token]: raise ValueError('Unbalanced source delimiters')
            _,start=stack.pop(); pairs[start]=i
    if stack: raise ValueError('Unbalanced source delimiters')
    return pairs

def syntax_features(sources,version=''):
    result=dict.fromkeys(SYNTAX_FIELDS,0)
    match=re.search(r'(\d+)\.(\d+)\.(\d+)',version)
    legacy=bool(match and tuple(map(int,match.groups()))<(0,5,0))
    for source in sources.values():
        text=source['content']; masked=mask_source(text)
        for key,value in line_metrics(text).items(): result[key]+=value
        tokens=TOKEN.findall(masked); pairs=pairs_for(tokens)

        def delimiter(start,end):
            i=start; initialized=False
            while i<end:
                token=tokens[i]
                if token=='=': initialized=True
                if token in ('(','['): i=pairs[i]+1; continue
                if token=='{' and initialized: i=pairs[i]+1; continue
                if token in ('{',';'): return i
                i+=1
            raise ValueError('Incomplete source declaration')

        def function(start,end,contract_name=None):
            boundary=delimiter(start,end); header=tokens[start:boundary]
            body_end=pairs[boundary] if tokens[boundary]=='{' else boundary
            name=header[1] if len(header)>1 and re.fullmatch(r'[A-Za-z_$][\w$]*',header[1]) else ''

            opening=start+1 if not name else start+2
            attributes=[]; cursor=pairs.get(opening,opening)+1
            while cursor<boundary:
                if tokens[cursor] in ('(','['): cursor=pairs[cursor]+1; continue
                attributes.append(tokens[cursor]); cursor+=1
            function_type_variable=(not name and tokens[boundary]==';' and
                any(t not in ('external','internal','public','private','pure','view','payable','constant','returns')
                    for t in attributes))
            if function_type_variable:
                result['StateVars_Total']+=1
                result['Public_StateVars']+=int('public' in attributes)
                return body_end+1,False
            normal=tokens[start]=='function' and bool(name) and not (legacy and name==contract_name)
            if normal:
                visibility=next((t for t in attributes if t in ('public','external','internal','private')),None)
                if visibility is None: visibility='public' if legacy else 'internal' if contract_name is None else None
                if visibility: result[visibility.title()+'_Func']+=1
                for value in ('pure','view','payable'):
                    result[value.title()+'_Func']+=int(value in attributes or value=='view' and 'constant' in attributes)
            has_body=tokens[boundary]=='{'
            if has_body:
                result['SyntaxComplexity']+=1
                cursor=boundary+1
                while cursor<body_end:
                    if tokens[cursor]=='assembly':
                        block=cursor+1
                        while block<body_end and tokens[block]!='{': block+=1
                        if block<body_end: cursor=pairs[block]+1; continue
                    result['SyntaxComplexity']+=int(tokens[cursor] in ('if','for','while','?','&&','||','catch'))
                    
                    cursor+=1
            return body_end+1,has_body and body_end>boundary+1

        i=0
        while i<len(tokens):
            kind=tokens[i]
            if kind in ('contract','library','interface'):
                if i+1>=len(tokens): raise ValueError('Missing contract name')
                name=tokens[i+1]; block=delimiter(i+2,len(tokens))
                if tokens[block]!='{': raise ValueError('Missing contract body')
                end=pairs[block]
                result[{'contract':'Contracts','library':'Libraries','interface':'Interfaces'}[kind]]+=1
                abstract=i>0 and tokens[i-1]=='abstract'
                result['AbstractDeclared']+=int(kind=='contract' and abstract)
                cursor=block+1; concrete_body=False
                while cursor<end:
                    if tokens[cursor]==';': cursor+=1; continue
                    if tokens[cursor] in ('function','constructor','fallback','receive','modifier'):
                        cursor,has_body=function(cursor,end,name); concrete_body|=has_body
                        continue
                    boundary=delimiter(cursor,end)
                    first=tokens[cursor]
                    if tokens[boundary]=='{': cursor=pairs[boundary]+1; continue
                    if first not in ('event','error','using','type','struct','enum') and re.fullmatch(r'[A-Za-z_$][\w$]*',first):
                        declaration=tokens[cursor:boundary]
                        declaration=declaration[:declaration.index('=')] if '=' in declaration else declaration
                        result['StateVars_Total']+=1
                        result['Public_StateVars']+=int('public' in declaration)
                    cursor=boundary+1
                result['ContractsWithBodySyntax']+=int(kind=='contract' and not abstract and concrete_body)
                i=end+1
            elif kind=='function': i,_=function(i,len(tokens))
            else: i+=1

        def call(names):
            return any(t in names and j+1<len(tokens) and tokens[j+1]=='(' and
                       (j==0 or tokens[j-1]!='function') for j,t in enumerate(tokens))
        patterns={
            'Experimental':r'\bpragma\s+experimental\b',
            'TryCatch':r'\btry\b', 'Unchecked':r'\bunchecked\s*\{',
            'FundsSyntax':r'\bpayable\b|\breceive\s*\(|\.\s*balance\b|\bvalue\s*:',
            'TransferOrSendSyntax':r'\.\s*(?:transfer|send)\s*\(',
            'LowLevelCallSyntax':r'\.\s*(?:call|callcode|delegatecall|staticcall)\s*[({.]',
            'Create2Syntax':r'\bcreate2\s*\(|\bnew\s+[\w.]+\s*\{[^}]*\bsalt\s*:',
        }
        for key,pattern in patterns.items(): result[key]|=int(bool(re.search(pattern,masked)))
        for key,value in corrected_flags(masked).items(): result[key]|=value
        for key,names in [('SelfDestructSyntax',('selfdestruct','suicide')),
                          ('HashFuncSyntax',('keccak256','sha3','sha256','ripemd160')),
                          ('ECRecoverSyntax',('ecrecover',))]: result[key]|=int(call(names))
    return result
