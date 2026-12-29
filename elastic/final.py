import numpy as np, re, csv, collections, json
BOHR=0.529177210903

def mat3(src, after):
    i=src.index(after)+len(after); rows=[]
    for line in src[i:].splitlines():
        s=line.split()
        if len(s)==3:
            try: rows.append([float(x) for x in s])
            except: break
        elif rows: break
    return np.array(rows[:3]) if len(rows)>=3 else None
def stress3(src):
    i=src.index("@@STRESS")+len("@@STRESS"); st=[]
    for line in src[i:].splitlines():
        s=line.split()
        if len(s)==6: st.append([float(x) for x in s[3:6]])
        elif st: break
    return np.array(st) if len(st)==3 else None

sysmap={r['phase']:r['crystal_system'] for r in csv.DictReader(open('phase_systems.csv'))}
data=collections.defaultdict(list)

def ingest(path, from_out=False):
    for b in open(path).read().split("@@@RUN")[1:]:
        ph,tag,_=b.splitlines()[0].strip().split("|")
        st=stress3(b)
        if from_out:
            m=re.search(r"@@ALAT\s+([\d.]+)",b)
            ax=mat3(b,"@@AXES")
            if m is None or ax is None: continue
            cell=ax*float(m.group(1))*BOHR
        else:
            cell=mat3(b,"@@CELL")
        if cell is None or st is None: continue
        conv=int(re.search(r"@@CONV\s+(\d+)",b).group(1))
        em=re.search(r"@@ERR\s+(\d+)",b)
        err=int(em.group(1)) if em else 0
        if conv<1 or err>0: continue
        data[ph].append(dict(tag=tag,cell=cell,raw=st))
for p in ["ALL2.raw","ALL3.raw","CR23.raw"]: ingest(p)
ingest("MO2N.raw", from_out=True)
# Mo2N appears in both ALL3 (bad cells) and MO2N: keep only MO2N version
data["Mo2N"]=[r for r in data["Mo2N"] if r["cell"] is not None and abs(np.linalg.det(r["cell"]))>1]
seen=set(); uniq=[]
for r in data["Mo2N"]:
    k=tuple(np.round(r["cell"].ravel(),6))
    if k in seen: continue
    seen.add(k); uniq.append(r)
data["Mo2N"]=uniq

def E(pairs):
    M=np.zeros((6,6))
    for (i,j,s) in pairs:
        M[i-1,j-1]+=s
        if i!=j: M[j-1,i-1]+=s
    return M
def basis_for(s):
    if s=="cubic": return [("C11",E([(1,1,1),(2,2,1),(3,3,1)])),("C12",E([(1,2,1),(1,3,1),(2,3,1)])),("C44",E([(4,4,1),(5,5,1),(6,6,1)]))]
    if s in ("tetragonal","hexagonal"): return [("C11",E([(1,1,1),(2,2,1)])),("C33",E([(3,3,1)])),("C12",E([(1,2,1)])),("C13",E([(1,3,1),(2,3,1)])),("C44",E([(4,4,1),(5,5,1)])),("C66",E([(6,6,1)]))]
    if s=="trigonal": return [("C11",E([(1,1,1),(2,2,1)])),("C33",E([(3,3,1)])),("C12",E([(1,2,1)])),("C13",E([(1,3,1),(2,3,1)])),("C14",E([(1,4,1),(2,4,-1),(5,6,1)])),("C44",E([(4,4,1),(5,5,1)])),("C66",E([(6,6,1)]))]
    if s=="orthorhombic": return [(f"C{i}{i}",E([(i,i,1)])) for i in (1,2,3,4,5,6)]+[(f"C{i}{j}",E([(i,j,1)])) for (i,j) in [(1,2),(1,3),(2,3)]]
    if s=="monoclinic": return [(f"C{i}{i}",E([(i,i,1)])) for i in (1,2,3,4,5,6)]+[(f"C{i}{j}",E([(i,j,1)])) for (i,j) in [(1,2),(1,3),(2,3),(1,4),(2,4),(3,4),(5,6)]]
    raise ValueError(s)

def vrh(C):
    S=np.linalg.inv(C)
    BV=(C[0,0]+C[1,1]+C[2,2]+2*(C[0,1]+C[0,2]+C[1,2]))/9
    GV=(C[0,0]+C[1,1]+C[2,2]-(C[0,1]+C[0,2]+C[1,2])+3*(C[3,3]+C[4,4]+C[5,5]))/15
    BR=1/(S[0,0]+S[1,1]+S[2,2]+2*(S[0,1]+S[0,2]+S[1,2]))
    GR=15/(4*(S[0,0]+S[1,1]+S[2,2])-4*(S[0,1]+S[0,2]+S[1,2])+3*(S[3,3]+S[4,4]+S[5,5]))
    BH=(BV+BR)/2; GH=(GV+GR)/2
    Eo=9*BH*GH/(3*BH+GH); nu=(3*BH-2*GH)/(2*(3*BH+GH))
    AU=5*GV/GR+BV/BR-6
    return dict(BV=BV,BR=BR,BH=BH,GV=GV,GR=GR,GH=GH,E=Eo,nu=nu,BG=BH/GH,AU=AU)

res={}
print(f"{'phase':11s} {'system':13s} {'n':>3s} {'RMS%':>5s} {'eigmin':>7s}  C11    C12    C44    C66    BH     GH     E      B/G")
for ph in sorted(data):
    base=ph.replace("_old","")
    s=sysmap.get(base); runs=data[ph]
    if s is None or len(runs)<4: print(f"{ph:11s} SKIP n={len(runs)} sys={s}"); continue
    bs=basis_for(s)
    if len(runs)*6 < len(bs)+6: print(f"{ph:11s} SKIP underdetermined n={len(runs)}"); continue
    Aref=np.mean([r["cell"] for r in runs],axis=0); Ainv=np.linalg.inv(Aref)
    rows=[];y=[]
    for r in runs:
        F=(Ainv@r["cell"]).T; eps=0.5*(F+F.T)-np.eye(3)
        ev=np.array([eps[0,0],eps[1,1],eps[2,2],2*eps[1,2],2*eps[0,2],2*eps[0,1]])
        st=-r["raw"]/10.0
        y.append(np.array([st[0,0],st[1,1],st[2,2],st[1,2],st[0,2],st[0,1]]))
        rows.append(np.column_stack([B@ev for _,B in bs]))
    n=len(runs)
    Af=np.hstack([np.vstack(rows),np.tile(np.eye(6),(n,1))]); yv=np.concatenate(y)
    sol,_,rank,_=np.linalg.lstsq(Af,yv,rcond=None)
    p=sol[:len(bs)]; s0=sol[len(bs):]
    rms=np.sqrt(np.mean((Af@sol-yv)**2)); rng=np.abs(yv-np.tile(s0,n)).max()
    C=sum(v*B for v,(_,B) in zip(p,bs)); eig=np.linalg.eigvalsh(C)
    if rank<Af.shape[1]: print(f"{ph:11s} RANK-DEFICIENT {rank}/{Af.shape[1]} -- skipped"); continue
    m=vrh(C)
    res[ph]=dict(system=s,C=C.tolist(),rms=float(rms),rng=float(rng),rms_pct=float(100*rms/rng),
                 eigmin=float(eig.min()),n=n,s0=s0.tolist(),**{k:float(v) for k,v in m.items()})
    print(f"{ph:11s} {s:13s} {n:3d} {100*rms/rng:5.1f} {eig.min():7.1f} {C[0,0]:6.1f} {C[0,1]:6.1f} {C[3,3]:6.1f} {C[5,5]:6.1f} {m['BH']:6.1f} {m['GH']:6.1f} {m['E']:6.1f} {m['BG']:5.2f}")
json.dump(res,open("final_results.json","w"),indent=1)
print(f"\nphases fitted: {len(res)}")
