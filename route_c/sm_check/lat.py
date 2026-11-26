# Referee test: nonabelian overlap WB phase on a tiny lattice vs  S^{A1..A5} x (abelian F5 multilinear form).
import numpy as np, itertools, math, sys, time
from numpy.polynomial import chebyshev as Ch
sys.path.insert(0,'.')
from weights import rep, F, sig, lam
dims=tuple(int(x) for x in sys.argv[1].split(',')); V=int(np.prod(dims)); m0=-1.0
Z=np.zeros((2,2),complex); I2=np.eye(2)
gam=[np.block([[Z,-1j*s],[1j*s,Z]]) for s in sig]+[np.block([[Z,I2],[I2,Z]])]
g5=gam[0]@gam[1]@gam[2]@gam[3]; assert np.allclose(g5,np.diag(np.diag(g5))); g5d=np.diag(g5).real
sites=list(itertools.product(*[range(L) for L in dims])); idx={x:i for i,x in enumerate(sites)}
def nb(x,mu):
    y=list(x); y[mu]=(y[mu]+1)%dims[mu]; sgn=-1.0 if (mu==3 and x[mu]==dims[mu]-1) else 1.0  # antiperiodic in dir 4
    return idx[tuple(y)],sgn
NB=[[nb(x,mu) for mu in range(4)] for x in sites]
def H_of(U,d):
    """U[x][mu] = d x d link matrices; returns H = g5 (D_W + m0), dense (V*4*d)."""
    D=np.zeros((V,4,d,V,4,d),complex)
    I4=np.eye(4)
    for i in range(V):
        for mu in range(4):
            j,sg=NB[i][mu]; u=U[i,mu]*sg
            # forward hop x -> x+mu:  1/2 (gam-1) U ;  backward hop (x+mu) -> x: -1/2 (gam+1) U^dagger
            D[i,:,:,j,:,:]+=np.einsum('ab,cd->acbd',0.5*(gam[mu]-I4),u)
            D[j,:,:,i,:,:]+=np.einsum('ab,cd->acbd',-0.5*(gam[mu]+I4),u.conj().T)
        D[i,:,:,i,:,:]+=np.einsum('ab,cd->acbd',(4+m0)*I4,np.eye(d))
    D=D.reshape(V*4*d,V*4*d)
    G=np.kron(np.eye(V),np.kron(np.diag(g5d),np.eye(d)))
    return G@D
def plus_space(H):
    w,v=np.linalg.eigh(H); assert abs(H-H.conj().T).max()<1e-12
    n=H.shape[0]//2; assert w[n-1]<0<w[n], (w[n-1],w[n])
    return v[:,n:]
class Rep:
    def __init__(self,T):
        self.T=T; self.d=d=T.shape[1]
        U0=np.tile(np.eye(d,dtype=complex),(V,4,1,1)); self.V0=plus_space(H_of(U0,d))
        sel=np.kron(np.ones(V),np.kron((g5d>0).astype(float),np.ones(d)))>0; self.sel=sel
        s0,l0=np.linalg.slogdet(self.V0[sel,:]); self.ph0=np.angle(s0)
    def theta(self,Afield,s):
        """Afield: (nA,V,4) real; links exp(i s sum_A A^A T^A); WB phase relative to free"""
        M=np.einsum('axm,aij->xmij',Afield,self.T)
        w,W=np.linalg.eigh(M); U=np.einsum('xmik,xmk,xmjk->xmij',W,np.exp(1j*s*w),W.conj())
        Vp=plus_space(H_of(U,self.d))
        sg,_=np.linalg.slogdet(self.V0[self.sel,:].conj().T.conj()@ (Vp@(Vp.conj().T@self.V0))[self.sel,:]*0+ (Vp@(Vp.conj().T@self.V0))[self.sel,:])
        th=np.angle(sg)-self.ph0
        return (th+np.pi)%(2*np.pi)-np.pi
def coef5(fun,smax,N):
    """odd-polynomial coefficients of fun(s) by Chebyshev interpolation on [-smax,smax]"""
    xs=np.cos(np.pi*(np.arange(N)+0.5)/N); ys=np.array([fun(smax*x) for x in xs])
    c=Ch.chebfit(xs,ys,N-1); p=Ch.cheb2poly(c)
    return p/smax**np.arange(len(p)), c
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[2])); amp=float(sys.argv[3]); smax=float(sys.argv[4]); N=int(sys.argv[5])
    act=[int(a) for a in sys.argv[6].split(',')]   # active boson indices among 0..11
    gY,g2,gs=1/6,1.0,1.0
    nA=len(act); A=amp*rng.uniform(-1,1,(nA,V,4))
    t0=time.time()
    # abelian unit-charge rep
    ab=Rep(np.ones((1,1,1),complex))
    # sanity: C symmetry of single abelian charge
    p,c=coef5(lambda s: ab.theta(A[:1],s),smax,N)
    print("abelian unit charge, field 0: coefficients s^1..s^7:",np.array2string(p[1:8],precision=6)," cheb tail",abs(c[-3:]).max())
    # polarisation tensor of F5 on the nA fields: F5[sum c_a A^a] = sum_monomials p_ms c^ms
    mons=list(itertools.combinations_with_replacement(range(nA),5)); nm=len(mons); npts=int(1.3*nm)+5
    C=rng.normal(size=(npts,nA)); C/=np.linalg.norm(C,axis=1)[:,None]
    f5=np.zeros(npts); f3=np.zeros(npts)
    for k in range(npts):
        B=np.einsum('a,axm->xm',C[k],A)[None]
        p,c=coef5(lambda s: ab.theta(B,s),smax,N); f5[k]=p[5]; f3[k]=p[3]
    Mm=np.array([[np.prod(C[k,list(ms)]) for ms in mons] for k in range(npts)])
    pm,res,rk,sv=np.linalg.lstsq(Mm,f5,rcond=None)
    print(f"abelian F5 polarisation: {nm} monomials from {npts} points, fit resid {abs(Mm@pm-f5).max():.2e}, |f5| typical {abs(f5).mean():.3e}, cond {sv[0]/sv[-1]:.1f}; t={time.time()-t0:.0f}s")
    def predict(fields):
        tot=0
        for _,q,d,c_ in fields:
            T=rep(q,d,c_,gY,g2,gs)[act]
            for ms,pv in zip(mons,pm):
                perms=set(itertools.permutations(ms)); st=0
                for pp in perms:
                    m=T[pp[0]]
                    for i in pp[1:]: m=m@T[i]
                    st+=np.trace(m)
                tot+=(st/len(perms)).real*pv
        return tot
    reps={f[0]:Rep(rep(f[1],f[2],f[3],gY,g2,gs)[act]) for f in F}
    def run(fields,label):
        p,c=coef5(lambda s: sum(reps[f[0]].theta(A,s) for f in fields),smax,N)
        pr=predict(fields)
        print(f"{label}: lattice coefficients s^1..s^7 = {np.array2string(p[1:8],precision=5)}\n     a5(lattice) = {p[5]:.8e}   S.F5 prediction = {pr:.8e}   ratio = {p[5]/pr:.6f}   cheb tail {abs(c[-3:]).max():.1e}; t={time.time()-t0:.0f}s")
    run(F,"full generation")
    run([F[0]],"Q alone (anomalous control)")
    run([F[0],F[3]],"Q+L (control)")
    # conjugation check: 3 vs 3bar with same charge
    Tq=rep(2,False,1,gY,g2,gs)[act]; Tqb=rep(-2,False,-1,gY,g2,gs)[act]
    r1=Rep(Tq); r2=Rep(Tqb)
    for s in (0.3*smax,0.9*smax): print(f"R vs R*: theta_R({s:.2f})={r1.theta(A,s):+.12e}, theta_R*={r2.theta(A,s):+.12e}")
