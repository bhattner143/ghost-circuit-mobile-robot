"""FPK particle synthesis for a freely moving articulated fish in a stochastic wake.

Run: python fish_fpk_simulation.py --iterations 16 --ensemble 12
Requires numpy and matplotlib. No CFD or LLM is required.
This is the one-way, prescribed incompressible wake/anisotropic resistive-load
model in the paper, NOT a Navier-Stokes solver. No station tether or artificial
longitudinal force is used. The morphology is held constant within each trial.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Four planar rigid links; positions and angles are unconstrained in the plane.
N = 4
NJ = N-1
NQ = N+2
LENGTH = 0.30/N
MASS = 0.08
INERTIA = MASS*LENGTH**2/12
RHO = 1000.
# Projected area times drag coefficient, for the whole link.
CTA = 0.0015
CNA = 0.008
HALF = 0.5*LENGTH
# Two quadrature points resolve distributed force and fluid moment.
GAUSS = np.array([.5-.5/np.sqrt(3), .5+.5/np.sqrt(3)])
# Joint design box: N m/rad and N m s/rad.
LOW = np.r_[np.full(NJ,.006), np.full(NJ,.0008)]
HIGH = np.r_[np.full(NJ,.12), np.full(NJ,.018)]
BASE = np.r_[np.full(NJ,.065),np.full(NJ,.010)]
# Flow parameters (illustrative, not calibrated CFD data).
U0 = .08
AW = .22
KAPPA = 2*np.pi/.28
WIDTH = .10
FS = 1.3
DIFF = .15
# Physical trial and objective. All penalty coefficients have implied SI units.
HORIZON = 4.
DT = .008
TOL = .25                  # station radius (m)
ANGLE_LIMIT = 1.2          # rad
# A fixed joint torque policy; its gains are never optimised.
TORQUE_MAX = .035
KP, KD = .055, .004
# Selector mapping generalized angles to relative link angles.
H = np.zeros((N,NQ))
H[:,2] = 1.
for i in range(N):
    H[i,3:3+i] = 1.
IJ = np.zeros((NQ,NQ)); IJ[3:,3:] = np.eye(NJ)
ROT_MASS = INERTIA*H.T@H
EYE = np.eye(NQ)


def from_z(z):
    """Log-coordinate mapping preserves positive physical coefficients."""
    return LOW*np.exp(np.asarray(z)*np.log(HIGH/LOW))


def to_z(theta):
    return np.log(theta/LOW)/np.log(HIGH/LOW)


def geometry(q, v):
    """Kinematic Jacobians and centripetal acceleration for each sample.

    Link angles phi=H q. Position of a quadrature point equals the head
    position plus preceding link vectors plus a fraction of its own link.
    Its acceleration is J*qdd + Jdot*v; Jdot*v follows analytically.
    """
    phi = q @ H.T
    omega = v @ H.T
    tangent = np.stack((np.cos(phi),np.sin(phi)),axis=-1)
    normal = np.stack((-np.sin(phi),np.cos(phi)),axis=-1)
    begin = q[:,:2].copy()
    jac = np.zeros((len(q),2,NQ));jac[:,0,0]=1.;jac[:,1,1]=1.
    bias = np.zeros_like(begin)
    centers=[]; samples=[]
    for i in range(N):
        t, n = tangent[:,i],normal[:,i]
        Jdelta = LENGTH*n[:,:,None]*H[i][None,None,:]
        adelta = -LENGTH*t*omega[:,i,None]**2
        centers.append((jac+.5*Jdelta,bias+.5*adelta))
        for f in GAUSS:
            samples.append((i, begin+f*LENGTH*t, jac+f*Jdelta))
        begin += LENGTH*t; jac += Jdelta; bias += adelta
    return tangent,normal,centers,samples


def simulate(theta, seeds, dt=DT, duration=HORIZON, coherent=True, record=False):
    """Vectorised ensemble: each candidate is evaluated on the SAME random seeds.

    A semi-implicit frozen-coefficient step treats joint stiffness/damping and
    anisotropic fluid resistance implicitly for numerical stability.
    The random phase follows Euler-Maruyama, inducing a joint FPK density.
    """
    theta=np.atleast_2d(theta)
    nc, ns = len(theta),len(seeds)
    n = nc*ns
    k=np.repeat(theta[:,:NJ],ns,axis=0); c=np.repeat(theta[:,NJ:],ns,axis=0)
    rngs=[np.random.default_rng(int(s)) for s in seeds]
    gamma0=np.array([r.uniform(0,2*np.pi) for r in rngs])
    freq=np.array([r.uniform(.88,1.12)*FS for r in rngs])
    noise=np.stack([r.normal(size=round(duration/dt)) for r in rngs],axis=1)
    gamma=np.tile(gamma0,nc)
    freq=np.tile(freq,nc)
    q=np.zeros((n,NQ));v=np.zeros_like(q)
    cost=np.zeros(n); energy=np.zeros(n); fluid_work=np.zeros(n)
    maxerr=np.zeros(n); peakbend=np.zeros(n)
    pose_cost=np.zeros(n)
    history=[]
    nsteps=round(duration/dt)
    # Construct the effective stiffness and damping matrices once per candidate.
    diagK=np.zeros((n,NQ));diagK[:,3:]=k
    diagC=np.zeros((n,NQ));diagC[:,3:]=c
    jointK=diagK[:,None,:]*EYE
    jointC=diagC[:,None,:]*EYE
    for step in range(nsteps):
        t=step*dt
        tangent, normal, centers, samples=geometry(q,v)
        M=np.broadcast_to(ROT_MASS,(n,NQ,NQ)).copy()
        bias=np.zeros((n,NQ))
        for J, a in centers:
            M += MASS*np.einsum('nai,naj->nij',J,J)
            bias += MASS*np.einsum('nai,na->ni',J,a)
        # Prescribed divergence-free streamfunction:
        # Psi=U0*y+(AW/KAPPA)*exp(-y²/(2 WIDTH²))*cos(KAPPA*x-gamma).
        # Incoherent control = phase rapidly decorrelated, same marginal phase.
        Qflow=np.zeros_like(v); hydD=np.zeros_like(M)
        for i, pos, J in samples:
            x,y=pos.T
            envelope=np.exp(-.5*(y/WIDTH)**2)
            phase=KAPPA*x-gamma
            water=np.stack((U0-AW/KAPPA*y/WIDTH**2*envelope*np.cos(phase),
                            AW*envelope*np.sin(phase)),axis=1)
            relative=water-np.einsum('nai,ni->na',J,v)
            tt,nn=tangent[:,i],normal[:,i]
            wt=np.sum(relative*tt,axis=1);wn=np.sum(relative*nn,axis=1)
            # Each quadrature point carries half the link projected area.
            # F=Rt*relative, with Rt computed from current |relative components|.
            Rt=(.25*RHO*CTA*np.abs(wt))[:,None,None]*tt[:,:,None]*tt[:,None,:]
            Rt+=(.25*RHO*CNA*np.abs(wn))[:,None,None]*nn[:,:,None]*nn[:,None,:]
            RJ=np.einsum('nab,nbj->naj',Rt,J)
            hydD+=np.einsum('nai,naj->nij',J,RJ)
            Qflow+=np.einsum('nai,nab,nb->ni',J,Rt,water)
        # Same bounded controller for every morphology. Downstream displacement
        # increases wave amplitude, and lateral/heading error modulates joint 1.
        amp=np.clip(.28+1.3*q[:,0],.12,.75)
        target=amp[:,None]*np.sin(2*np.pi*FS*t-np.arange(NJ)*.9)
        target[:,0]+=np.clip(-1.2*q[:,1]-.45*np.sin(q[:,2]),-.4,.4)
        tau=np.clip(KP*(target-q[:,3:])-KD*v[:,3:],-TORQUE_MAX,TORQUE_MAX)
        active=np.zeros_like(v);active[:,3:]=tau
        # Semi-implicit Euler solve: M dv/dt = active - K*q_new - C*v_new
        # + Qflow - hydD*v_new - bias. This does not add a virtual tether.
        A=M+dt*(jointC+hydD)+dt**2*jointK
        rhs=np.einsum('nij,nj->ni',M,v)+dt*(active-diagK*q+Qflow-bias)
        v=np.linalg.solve(A,rhs[...,None])[...,0]
        q+=dt*v
        # Wrap only global heading (relative joint angles remain physical).
        q[:,2]=(q[:,2]+np.pi)%(2*np.pi)-np.pi
        phase_diff=DIFF if coherent else 30.
        gamma+=2*np.pi*freq*dt+np.sqrt(2*phase_diff*dt)*np.tile(noise[step],nc)
        # Observer-defined deviation from station holding, not a prescribed gait.
        r2=q[:,0]**2+q[:,1]**2
        p_act=np.sum(np.maximum(0.,tau*v[:,3:]),axis=1)
        epose=1.5*r2+.04*(1-np.cos(q[:,2]))+.015*np.sum(v[:,:2]**2,axis=1)
        bend=.12*np.sum(np.maximum(0,np.abs(q[:,3:])-ANGLE_LIMIT)**2,axis=1)
        energy+=dt*p_act; pose_cost+=dt*epose
        cost+=dt*(p_act+epose+bend)
        maxerr=np.maximum(maxerr,np.sqrt(r2));peakbend=np.maximum(peakbend,np.max(np.abs(q[:,3:]),axis=1))
        fluid_work+=dt*np.sum(v*(Qflow-np.einsum('nij,nj->ni',hydD,v)),axis=1)
        if record and step%5==0:
            history.append(np.r_[t+dt,q[0],p_act[0],np.sqrt(r2[0]),energy[0]])
    # Terminal position penalty prevents cheap downstream drift from being rewarded.
    cost+=1.5*(q[:,0]**2+q[:,1]**2)
    success=(maxerr<=TOL)&(peakbend<=ANGLE_LIMIT)
    # Smooth excursion penalty encourages feasible behavior without hard jumps.
    cost+=3*np.maximum(0,maxerr-TOL)**2+np.maximum(0,peakbend-ANGLE_LIMIT)**2
    assert np.isfinite(cost).all(), 'Numerical divergence: decrease --dt'
    def mat(x):return x.reshape(nc,ns)
    result=dict(cost=mat(cost),energy=mat(energy),pose_cost=mat(pose_cost),
                max_error=mat(maxerr),peak_bend=mat(peakbend),success=mat(success),
                terminal_x=mat(q[:,0]),fluid_work=mat(fluid_work))
    if record:result['history']=np.array(history)
    return result


def train(iterations, ensemble, dt, seed):
    """FPK expectation via particles, matched central differences and line search."""
    z=to_z(BASE); h=.035
    seeds=np.arange(seed,seed+ensemble)
    rows=[]
    for i in range(iterations+1):
        # Central differences for all six log-scaled coordinates, in one batch.
        zp=np.clip(z+h*np.eye(2*NJ),0,1)
        zm=np.clip(z-h*np.eye(2*NJ),0,1)
        points=np.vstack([z,zp,zm])
        res=simulate(from_z(points),seeds,dt)
        vals=res['cost'].mean(axis=1)
        rows.append([i,vals[0],res['energy'][0].mean(),res['max_error'][0].mean(),
                     res['success'][0].mean(),*from_z(z)])
        print(f'{i:02d}: J={vals[0]:.5f}, E={rows[-1][2]:.5f}, max error={rows[-1][3]:.3f}, success={rows[-1][4]:.2f}',flush=True)
        if i==iterations:break
        grad=(vals[1:1+2*NJ]-vals[1+2*NJ:])/np.diag(zp-zm)
        direction=grad/(np.linalg.norm(grad)+1e-12)
        # Evaluate three projected steps on matched training randomness.
        candidates=np.clip(z-np.array([.22,.11,.055])[:,None]*direction,0,1)
        jc=simulate(from_z(candidates),seeds,dt)['cost'].mean(axis=1)
        best=np.argmin(jc)
        if jc[best]<vals[0]-1e-7:z=candidates[best]
    return from_z(z), np.asarray(rows)


def summary(res):
    return {key:float(value[0].mean()) for key,value in res.items() if key!='history'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iterations',type=int,default=16)
    p.add_argument('--ensemble',type=int,default=12)
    p.add_argument('--validation',type=int,default=64)
    p.add_argument('--dt',type=float,default=DT)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',default='fish_results')
    p.add_argument('--checks',action='store_true',help='Also compute paired standard errors and half-step validation')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    learned, h=train(args.iterations,args.ensemble,args.dt,args.seed)
    # Independent hold-out disturbances in both coherent and phase-disrupted flow.
    seeds=np.arange(args.seed+10000,args.seed+10000+args.validation)
    if not np.all(np.diff(h[:,1])<=1e-6):raise RuntimeError('Training cost increased')
    comparison={}
    for coherent in [True,False]:
        for label,theta in [('baseline',BASE),('learned',learned)]:
            res=simulate(theta,seeds,args.dt,coherent=coherent)
            comparison[('coherent_' if coherent else 'disrupted_')+label]=summary(res)
    result=dict(initial=BASE.tolist(),learned=learned.tolist(),
                training_initial=float(h[0,1]),training_final=float(h[-1,1]),
                comparison=comparison,dt=args.dt,iterations=args.iterations,
                ensemble=args.ensemble,validation=args.validation,seed=args.seed)
    (out/'fish_summary.json').write_text(json.dumps(result,indent=2))
    np.savetxt(out/'fish_history.csv',h,delimiter=',',comments='',
               header='iteration,cost,actuator_work_J,max_error_m,success,'+','.join([f'k{i+1}' for i in range(NJ)]+[f'c{i+1}' for i in range(NJ)]))
    fig,ax=plt.subplots(3,1,figsize=(6.5,6.5),sharex=True)
    ax[0].plot(h[:,0],h[:,1],lw=2,label='Expected cost');ax[0].set_ylabel('Cost (J-equivalent)')
    for i in range(NJ):
        ax[1].plot(h[:,0],h[:,5+i],label=f'$k_{i+1}$')
        ax[2].plot(h[:,0],h[:,5+NJ+i],label=f'$c_{i+1}$')
    ax[1].set_ylabel('Stiffness (N m/rad)');ax[2].set_ylabel('Damping (N m s/rad)')
    ax[2].set_xlabel('Morphology update')
    for a in ax:a.legend(frameon=False,ncol=3);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'fish_learning.pdf');fig.savefig(out/'fish_learning.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(6.5,4.2),sharex=True)
    for label,theta in [('Baseline',BASE),('Learned',learned)]:
        trace=simulate(theta,seeds[:1],args.dt,record=True)['history']
        ax[0].plot(trace[:,0],trace[:,-2],label=label)
        ax[1].plot(trace[:,0],trace[:,-1],label=label)
    ax[0].axhline(TOL,ls=':',color='0.4',label='Station radius')
    ax[0].set_ylabel('Station error (m)');ax[1].set_ylabel('Actuator work (J)');ax[1].set_xlabel('Time (s)')
    for a in ax:a.legend(frameon=False);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'fish_trajectory.png',dpi=180);plt.close(fig)
    # Paired validation comparison; each bar averages independent test trials.
    fig,ax=plt.subplots(1,2,figsize=(6.5,2.8))
    for i,key in enumerate(['cost','energy']):
        for j,flow in enumerate(['coherent','disrupted']):
            a=[comparison[flow+'_'+name][key] for name in ['baseline','learned']]
            ax[i].bar(np.arange(2)+j*.36,a,width=.33,label=flow.capitalize())
        ax[i].set_xticks([.18,1.18],['Baseline','Learned']);ax[i].set_ylabel('Cost (J-equivalent)' if i==0 else 'Work (J)')
    ax[0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/'fish_validation.pdf');fig.savefig(out/'fish_validation.png',dpi=180);plt.close(fig)
    if args.checks:
        # Re-evaluate paired baseline/learned trials and estimate standard errors.
        designs=np.vstack([BASE,learned])
        checks={}
        for coherent in [True,False]:
            rr=simulate(designs,seeds,args.dt,coherent=coherent)
            checks[str(coherent)]={}
            for key in ['cost','energy','max_error']:
                diff=rr[key][0]-rr[key][1]
                checks[str(coherent)][key]=dict(mean=float(diff.mean()),
                    se=float(diff.std(ddof=1)/np.sqrt(len(seeds))) if len(seeds)>1 else None)
        # Step-halving check of the same frozen designs, not retraining.
        rr=simulate(designs,seeds,args.dt/2)
        checks['half_dt']={key:rr[key].mean(axis=1).tolist()
                           for key in ['cost','energy','success','max_error']}
        (out/'fish_checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
