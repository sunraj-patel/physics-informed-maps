"""Refit the two Fe3C polymorphs from their strain_v3 runs and report the constants.

Run after /scratch/sunraj/Fe3C_{H,O}/strain_v3 complete. Harvest with harvest_fe3c.sh first.
Uses the MANIFEST's exact Cartesian strains where available, but by default recovers the
deformation gradient from the cell itself, as for every other phase.
"""
import numpy as np, re, sys, json, os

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

def E(pairs):
    M=np.zeros((6,6))
    for (i,j,s) in pairs:
        M[i-1,j-1]+=s
        if i!=j: M[j-1,i-1]+=s
    return M

BASIS={
 "hexagonal":[("C11",E([(1,1,1),(2,2,1)])),("C33",E([(3,3,1)])),("C12",E([(1,2,1)])),
              ("C13",E([(1,3,1),(2,3,1)])),("C44",E([(4,4,1),(5,5,1)])),("C66",E([(6,6,1)]))],
 "orthorhombic":[(f"C{i}{i}",E([(i,i,1)])) for i in (1,2,3,4,5,6)]+
                [(f"C{i}{j}",E([(i,j,1)])) for (i,j) in [(1,2),(1,3),(2,3)]],
}

def vrh(C):
    S=np.linalg.inv(C)
    BV=(C[0,0]+C[1,1]+C[2,2]+2*(C[0,1]+C[0,2]+C[1,2]))/9
    GV=(C[0,0]+C[1,1]+C[2,2]-(C[0,1]+C[0,2]+C[1,2])+3*(C[3,3]+C[4,4]+C[5,5]))/15
    BR=1/(S[0,0]+S[1,1]+S[2,2]+2*(S[0,1]+S[0,2]+S[1,2]))
    GR=15/(4*(S[0,0]+S[1,1]+S[2,2])-4*(S[0,1]+S[0,2]+S[1,2])+3*(S[3,3]+S[4,4]+S[5,5]))
    BH=(BV+BR)/2; GH=(GV+GR)/2
    return dict(BV=BV,BR=BR,BH=BH,GV=GV,GR=GR,GH=GH,
                E=9*BH*GH/(3*BH+GH), nu=(3*BH-2*GH)/(2*(3*BH+GH)),
                BG=BH/GH, AU=5*GV/GR+BV/BR-6)

def fit(raw_path, system, label):
    runs=[]
    for b in open(raw_path).read().split("@@@RUN")[1:]:
        tag=b.splitlines()[0].strip()
        cell=mat3(b,"@@CELL"); st=stress3(b)
        if cell is None or st is None: continue
        conv=int(re.search(r"@@CONV\s+(\d+)",b).group(1))
        err=int(re.search(r"@@ERR\s+(\d+)",b).group(1))
        if conv<1 or err>0:
            print(f"  skip {tag}: conv={conv} err={err}"); continue
        runs.append((tag,cell,st))
    if len(runs)<8:
        print(f"{label}: only {len(runs)} usable runs -- NOT ENOUGH, aborting"); return None
    bs=BASIS[system]
    Aref=np.mean([c for _,c,_ in runs],axis=0); Ainv=np.linalg.inv(Aref)
    rows=[];y=[]
    for tag,cell,st in runs:
        F=(Ainv@cell).T; eps=0.5*(F+F.T)-np.eye(3)
        ev=np.array([eps[0,0],eps[1,1],eps[2,2],2*eps[1,2],2*eps[0,2],2*eps[0,1]])
        s=-st/10.0
        y.append(np.array([s[0,0],s[1,1],s[2,2],s[1,2],s[0,2],s[0,1]]))
        rows.append(np.column_stack([B@ev for _,B in bs]))
    n=len(runs)
    Af=np.hstack([np.vstack(rows),np.tile(np.eye(6),(n,1))]); yv=np.concatenate(y)
    sol,_,rank,_=np.linalg.lstsq(Af,yv,rcond=None)
    p=sol[:len(bs)]; s0=sol[len(bs):]
    rms=float(np.sqrt(np.mean((Af@sol-yv)**2))); rng=float(np.abs(yv-np.tile(s0,n)).max())
    C=sum(v*B for v,(_,B) in zip(p,bs)); eig=np.linalg.eigvalsh(C)
    m=vrh(C)
    print(f"\n=== {label} ({system}) n={n} rank={rank}/{Af.shape[1]} "
          f"RMS={rms:.3f} GPa ({100*rms/rng:.1f}%) eigmin={eig.min():.1f}")
    print(f"  sigma0 = {np.round(s0,2)}  <- should be near zero for a converged relax")
    for nm,v in zip([a for a,_ in bs],p): print(f"  {nm} = {v:7.1f}")
    if system=="hexagonal":
        d=dict(zip([a for a,_ in bs],p))
        print(f"  identity check: C66={d['C66']:.1f} vs (C11-C12)/2={(d['C11']-d['C12'])/2:.1f}")
    print(f"  B_H={m['BH']:.2f} G_H={m['GH']:.2f} E={m['E']:.2f} nu={m['nu']:.3f} "
          f"B/G={m['BG']:.2f} A_U={m['AU']:.2f}")
    born=all(C[i,i]>0 for i in range(6)) and np.linalg.det(C)>0 and eig.min()>0
    print(f"  Born: {'PASS' if born else 'FAIL'}")
    return dict(system=system,C=C.tolist(),rms=rms,rng=rng,rms_pct=100*rms/rng,
                eigmin=float(eig.min()),n=n,s0=s0.tolist(),born=bool(born),
                **{k:float(v) for k,v in m.items()})

if __name__=="__main__":
    out={}
    for ph,sysname,raw in [("Fe3C_H","hexagonal","FE3C_H_v3.raw"),
                           ("Fe3C_O","orthorhombic","FE3C_O_v3.raw")]:
        if not os.path.exists(raw):
            print(f"{ph}: {raw} not present yet -- skipping"); continue
        r=fit(raw,sysname,ph)
        if r: out[ph]=r
    if out:
        json.dump(out,open("fe3c_refit.json","w"),indent=1)
        print(f"\nwrote fe3c_refit.json with {len(out)} phases")
