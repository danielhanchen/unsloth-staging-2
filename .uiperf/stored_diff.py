"""stored_diff.py snaps.json REF OTHER : which stored fields differ between two arms, per role and field, with one example."""
import json,collections,sys,re,difflib
s=json.load(open(sys.argv[1])); R,O=sys.argv[2:4]; c=collections.Counter(); ex={}
L=lambda t: json.loads(re.sub(r'": #', '": "#"', t))
def flat(o,p=""):
    if isinstance(o,dict):
        if not o: yield p,"{}"
        for k,v in o.items(): yield from flat(v,p+"."+k)
    elif isinstance(o,list):
        if not o: yield p,"[]"
        for v in o: yield from flat(v,p+"[]")
    else: yield p,o
for k in s[R]:
    if not k.startswith("SERVER"): continue
    A,B=s[R][k],s[O].get(k,[])
    if len(A)!=len(B): print(k,"rows",len(A),len(B))
    for i,(x,y) in enumerate(zip(A,B)):
        if x==y: continue
        try: x,y=L(x),L(y)
        except ValueError as e: print("unreadable",k,i,e); continue
        fx,fy=collections.defaultdict(list),collections.defaultdict(list)
        for p,v in flat(x): fx[p].append(v)
        for p,v in flat(y): fy[p].append(v)
        for p in set(fx)|set(fy):
            if fx.get(p)!=fy.get(p): c[(x["role"],p)]+=1; ex[(x["role"],p)]=(k,i,str(fx.get(p))[:110],str(fy.get(p))[:110])
for k,v in c.most_common(): print(v,k,ex[k])
if "-v" in sys.argv:
    r=[L(x) for x in s[R]['SERVER other window caught up']]; m=[x for x in r if x["role"]=="assistant" and "serverManaged" in json.dumps(x["metadata"])][-1]; print("--- last server reply",json.dumps(m["metadata"])[:1800])
    for k in s[R]:
        if not k.startswith("SERVER") and s[R][k]!=s[O].get(k): print("---",k,"\n"+"\n".join(x[:200] for x in list(difflib.unified_diff(s[R][k],s[O].get(k,[]),lineterm="",n=4))[:30]))
