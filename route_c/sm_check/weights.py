# Independent recomputation of Sigma5, Sigma3 (referee). Own code; full 12^5 tensor by einsum.
import numpy as np, itertools, math, sys
sig=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.]).astype(complex)]
lam=[]
def E(i,j):
    m=np.zeros((3,3),complex); m[i,j]=1; return m
for (i,j) in [(0,1),(0,2),(1,2)]:
    lam.append(E(i,j)+E(j,i)); lam.append(-1j*E(i,j)+1j*E(j,i))
lam.append(np.diag([1,-1,0]).astype(complex)); lam.append(np.diag([1,1,-2]).astype(complex)/np.sqrt(3))
# note: ordering differs from Gell-Mann numbering; irrelevant for invariant sums. check normalisation
for a in range(8):
    for b in range(8):
        assert abs(np.trace(lam[a]@lam[b])-2*(a==b))<1e-12
# fields: name, q=6Y, isdoublet, colour (+1 triplet, -1 antitriplet, 0 singlet)
F=[("Q",1,True,1),("uc",-4,False,-1),("dc",2,False,-1),("L",-3,True,0),("ec",6,False,0)]
assert sum(q*(2 if d else 1)*(3 if c else 1) for _,q,d,c in F)==0
assert sum(q**3*(2 if d else 1)*(3 if c else 1) for _,q,d,c in F)==0
assert sum(q**5*(2 if d else 1)*(3 if c else 1) for _,q,d,c in F)==4320
def rep(q,dbl,col,g,g2,gs):
    """12 coupling-dressed generators: g*q (g=g'/6), g2*sigma/2, gs*lambda/2 or -gs*lambda^*/2"""
    d2=2 if dbl else 1; d3=3 if col else 1
    T=[g*q*np.eye(d2*d3,dtype=complex)]
    for a in range(3):
        T.append(g2*np.kron(sig[a]/2,np.eye(d3)) if dbl else np.zeros((d2*d3,)*2,complex))
    for a in range(8):
        if col==1: t=lam[a]/2
        elif col==-1: t=-lam[a].conj()/2
        else: t=np.zeros((1,1),complex)
        T.append(gs*np.kron(np.eye(d2),t))
    return np.array(T)
def Stensor(g,g2,gs,fields=F,sub=None):
    S=0
    for _,q,d,c in fields:
        T=rep(q,d,c,g,g2,gs)
        if sub is not None: T=T[sub]
        O=np.einsum('aij,bjk,ckl,dlm,emi->abcde',T,T,T,T,T,optimize=True)
        S=S+sum(O.transpose(p) for p in itertools.permutations(range(5)))/120
    assert abs(S.imag).max()<1e-12
    return S.real
def sigmas(S):
    s5=(S**2).sum(); V=np.einsum('aabcd->bcd',S); return s5,(V**2).sum()
typ=np.array([0]+[1]*3+[2]*8)
if __name__=="__main__":
    c5,c3=2.37e-3,0.81e-3; Q5=4320
    for gp in (0.36, math.sqrt(4*math.pi/100)):
        g=gp/6; g2=math.sqrt(4*math.pi/30)
        Sh=Stensor(g,0,0); h5,h3=sigmas(Sh); vh=(c5*h5+c3*h3)/Q5**2
        print(f"\n=== g'={gp:.4f} g={g:.5f}: hypercharge alone Sigma5={h5:.6e} Sigma3={h3:.6e}  g^10 Q5^2={g**10*Q5**2:.6e}  <th^2>/V={vh:.3e}  L={vh**-.25:.0f}  3gen L={(9*vh)**-.25:.0f}")
        for als in (0.1,0.3):
            gs=math.sqrt(4*math.pi*als)
            S=Stensor(g,g2,gs); s5,s3=sigmas(S); v=(c5*s5+c3*s3)/Q5**2
            # by structure
            W={}
            for idx in itertools.product(range(12),repeat=5):
                x=S[idx]
                if abs(x)>1e-15:
                    p=tuple(int((typ[list(idx)]==t).sum()) for t in range(3)); W[p]=W.get(p,0)+x*x
            print(f"alpha_s={als}: g2={g2:.4f} gs={gs:.4f} Sigma5={s5:.5e} Sigma3={s3:.5e} S3/S5={s3/s5:.3f}  <th^2>/V={v:.3e}  ratio to hyp={v/vh:.3e}  ratio to 1.9e-15={v/1.9e-15:.3e}  L1={v**-.25:.1f} L3={(9*v)**-.25:.1f}")
            for p,w in sorted(W.items(),key=lambda t:-t[1]): print(f"    (kY,mSU2,nSU3)={p}: {w:.4e}  frac {w/s5:.4f}")
            # which fields give the (0,2,3) term
            for f in F:
                Sf=Stensor(g,g2,gs,fields=[f]); 
                w=sum(Sf[idx]**2 for idx in itertools.product(range(1,4),range(1,4),range(4,12),range(4,12),range(4,12)))*10
                print(f"    field {f[0]}: (0,2,3) weight alone {w:.4e}")
            # c5-only and Sigma3 share
            print(f"    c5 part {c5*s5/Q5**2:.3e}, c3 part {c3*s3/Q5**2:.3e}; errors: c5 +-0.16, c3 +-0.05 -> rel err {math.hypot(0.16e-3*s5,0.05e-3*s3)/(c5*s5+c3*s3):.3f}")
    # analytic weights at unit couplings in Y=q/6 units
    S=Stensor(1/6,1,1); W={}
    for idx in itertools.product(range(12),repeat=5):
        x=S[idx]
        if abs(x)>1e-15:
            p=tuple(int((typ[list(idx)]==t).sum()) for t in range(3)); W[p]=W.get(p,0)+x*x
    print("\nunit couplings (Y=q/6):",{k:round(v,5) for k,v in W.items()}, "expected 25/81=%.5f 5/54=%.5f 5/4 25/12=%.5f 5/4 25/4"%(25/81,5/54,25/12))
    # ordered-trace identity
    O=0; Sx=0; O4=0; O3=0
    for _,q,d,c in F:
        T=rep(q,d,c,1/6,1,1)
        o=np.einsum('aij,bjk,ckl,dlm,emi->abcde',T,T,T,T,T,optimize=True); O=O+o
        O4=O4+np.einsum('aij,bjk,ckl,dli->abcd',T,T,T,T,optimize=True); O3=O3+np.einsum('aij,bjk,cki->abc',T,T,T,optimize=True)
    print("generation: max|tr(12345)+tr(54321)-2S| =",abs(O+O.transpose(4,3,2,1,0)-2*S).max(), "  max|tr(12345)-S| =",abs(O-S).max(), " (single-commutator, C-even part survives)")
    print("generation: max|Im part tr(1234)-tr(4321)| =",abs(O4-O4.transpose(3,2,1,0)).max()," max|tr(123)| =",abs(O3).max())
    T=rep(1,True,1,1/6,1,1); o=np.einsum('aij,bjk,ckl,dlm,emi->abcde',T,T,T,T,T,optimize=True); SQ=sum(o.transpose(p) for p in itertools.permutations(range(5)))/120
    print("Q alone: max|tr(12345)+tr(54321)-2S| =",abs(o+o.transpose(4,3,2,1,0)-2*SQ).max())
