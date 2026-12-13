"""Render a 60 s talk video from the existing fish FPK simulation results.
Run in the project directory: python make_fish_video.py
Requires NumPy, Pillow, the fish simulator and FFmpeg. No invented trajectories.
"""
import os, subprocess, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import fish_fpk_simulation as sim

ROOT=Path(__file__).resolve().parent
W,H,FPS=1920,1080,24
DURATION=60
BG=(0,0,0); WHITE='#F1F5F9'; MUTED='#A5B4C1'; GRID='#26333E'
GOLD='#F4AF54'; CYAN='#53D9F0'; GREEN='#A6E3A1'; PINK='#F5A4D0'
JOINT=[CYAN,GREEN,PINK]
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
fonts={}
def font(sz,b=False):
    key=(sz,b)
    if key not in fonts: fonts[key]=ImageFont.truetype(BOLD if b else FONT,sz)
    return fonts[key]
def txt(d,xy,s,size=28,fill=WHITE,b=False,anchor='la'):
    d.text(xy,s,font=font(size,b),fill=fill,anchor=anchor)
def line(d,pts,fill=GRID,width=2): d.line(pts,fill=fill,width=width,joint='curve')
def rect(d,box,fill=None,outline=GRID,width=2,r=14):
    d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def arrow(d,x,y,dx,dy,fill='#345C68',width=2):
    l=math.hypot(dx,dy)
    if l<1: return
    xx,yy=x+dx,y+dy; a=math.atan2(dy,dx)
    line(d,[(x,y),(xx,yy)],fill,width)
    n=min(8,l*.35)
    d.polygon([(xx,yy),(xx-n*math.cos(a-.47),yy-n*math.sin(a-.47)),(xx-n*math.cos(a+.47),yy-n*math.sin(a+.47))],fill=fill)
def blend(a,b,z):
    return tuple(round((1-z)*x+z*y) for x,y in zip(a,b))

hist=np.loadtxt(ROOT/'fish_results/fish_history.csv',delimiter=',',skiprows=1)
stats=json.loads((ROOT/'fish_results/fish_summary.json').read_text())
seed=10052
# Re-run each recorded morphology on one selected, independent coherent-wake trial.
# This replay is for visualisation only; all training values come from saved history.
results=[]; traces=[]
for row in hist:
    rr=sim.simulate(row[5:], [seed],record=True)
    tr=rr['history']
    # The simulator records t, q=(x,y,psi,beta1,beta2,beta3), power, error, work.
    traces.append(np.vstack([np.zeros((1,tr.shape[1])),tr]))
    results.append({k:float(v[0,0]) for k,v in rr.items() if k!='history'})
# Exact random phase trajectory for the same simulator seed and step size.
rng=np.random.default_rng(seed)
phase0=rng.uniform(0,2*np.pi)
freq=rng.uniform(.88,1.12)*sim.FS
noise=rng.normal(size=round(sim.HORIZON/sim.DT))
phase=np.r_[phase0,phase0+np.cumsum(2*np.pi*freq*sim.DT+np.sqrt(2*sim.DIFF*sim.DT)*noise)]
phase_t=np.arange(len(phase))*sim.DT
def sample(i,t):
    tr=traces[i]; vals=np.array([np.interp(t,tr[:,0],tr[:,j]) for j in range(1,tr.shape[1])])
    # Last recorded sample is 3.968 s; use exact cumulative final work at 4 s.
    if t>=sim.HORIZON-.00001: vals[-1]=results[i]['energy']
    return vals
def setup_tank(box):
    x0,y0,x1,y1=box; scale=(y1-y0)/.57
    # Spatial units are metres, identical for both panels; centre target at x=0.
    origin=(x0+scale*.31,(y0+y1)/2)
    return scale,origin
def tank(d,box,i,t,color,label):
    x0,y0,x1,y1=box
    rect(d,box,fill='#05090B',outline='#263943')
    sc,(ox,oy)=setup_tank(box)
    def p(x,y):return (ox+sc*x,oy-sc*y)
    g=np.interp(t,phase_t,phase)
    # Vector arrows sample the actual divergence-free prescribed fluid velocity.
    for yy in np.linspace(-.235,.235,7):
        for xx in np.linspace(-.27,(x1-ox)/sc-.07,15):
            env=np.exp(-.5*(yy/sim.WIDTH)**2); a=sim.KAPPA*xx-g
            ux=sim.U0-sim.AW/sim.KAPPA*yy/sim.WIDTH**2*env*np.cos(a)
            uy=sim.AW*env*np.sin(a)
            sx,sy=p(xx,yy)
            arrow(d,sx,sy,ux*150,-uy*150,'#416A78',2)
    # Target circle for head position, not a physical tether.
    r=sim.TOL*sc
    for angle in range(0,360,15):
        d.arc((ox-r,oy-r,ox+r,oy+r),angle,angle+8,fill='#53717A',width=2)
    d.ellipse((ox-6,oy-6,ox+6,oy+6),outline=WHITE,width=2)
    line(d,[(ox-10,oy),(ox+10,oy)],WHITE,2); line(d,[(ox,oy-10),(ox,oy+10)],WHITE,2)
    # Actual head-position trajectory, drawn up to current time.
    tr=traces[i]; past=tr[tr[:,0]<=t]
    if len(past)>1: line(d,[p(x,y) for x,y in past[:,1:3]],color,3)
    vals=sample(i,t); q=vals[:6]
    phi=sim.H@q
    joints=np.vstack([q[:2],q[:2]+np.cumsum(sim.LENGTH*np.c_[np.cos(phi),np.sin(phi)],axis=0)])
    # Tapered articulated silhouette: centres and joint angles are simulated.
    radii=[.018,.024,.018,.013,.007]
    for j in range(4):
        a,z=joints[j],joints[j+1]; n=np.array([-np.sin(phi[j]),np.cos(phi[j])])
        poly=[a+radii[j]*n,z+radii[j+1]*n,z-radii[j+1]*n,a-radii[j]*n]
        d.polygon([p(*v) for v in poly],fill=color)
        line(d,[p(*a),p(*z)],'#C9ECF1' if i else '#FDE2BB',2)
    # Round head, joint markers, and tail fin follow instantaneous geometry.
    hx,hy=p(*joints[0]); rad=.017*sc
    d.ellipse((hx-rad,hy-rad,hx+rad,hy+rad),fill=color)
    normal=np.array([-np.sin(phi[0]),np.cos(phi[0])])
    ex,ey=p(*(joints[0]+.005*normal));d.ellipse((ex-3,ey-3,ex+3,ey+3),fill='#071219')
    for j in range(1,4):
        x,y=p(*joints[j]); rr=6
        d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=JOINT[j-1],outline='#14202A',width=2)
    tail=joints[-1]; tv=np.array([np.cos(phi[-1]),np.sin(phi[-1])]); nv=np.array([-tv[1],tv[0]])
    d.polygon([p(*tail),p(*(tail+.034*tv+.022*nv)),p(*(tail+.024*tv)),p(*(tail+.034*tv-.022*nv))],fill=color)
    # Scale bar, flow direction and station target label.
    txt(d,(x0+18,y0+16),'Flow field',19,MUTED)
    arrow(d,x1-118,y0+25,72,0,'#70B1BF',3)
    txt(d,(x1-130,y0+25),'mean flow',17,MUTED,anchor='rm')
    txt(d,(x0+18,y1-18),'Dashed region: 0.25 m station tolerance',18,MUTED,anchor='ls')
    x=x1-95; y=y1-32
    line(d,[(x,y),(x+.1*sc,y)],MUTED,3)
    txt(d,(x+.05*sc,y-5),'0.1 m',17,MUTED,anchor='ms')
    return vals[-1], vals[-2]

def chart(d,box,title,series,colors,labels,n,ylim,ticks,fmt):
    x0,y0,x1,y1=box
    rect(d,box,fill='#080D11',outline='#26343B')
    txt(d,(x0+20,y0+13),title,25,WHITE,True)
    # Legend drawn at right of title or under it.
    lx=x1-20
    for col,lab in reversed(list(zip(colors,labels))):
        width=d.textlength(lab,font=font(19))
        txt(d,(lx,y0+20),lab,19,col,anchor='ra')
        line(d,[(lx-width-27,y0+31),(lx-width-7,y0+31)],col,4); lx-=width+43
    l=x0+72; r=x1-26; top=y0+60; bot=y1-51
    def px(k):return l+(r-l)*k/16
    def py(v):return bot-(bot-top)*(v-ylim[0])/(ylim[1]-ylim[0])
    for v in ticks:
        y=py(v); line(d,[(l,y),(r,y)],GRID,1)
        txt(d,(l-9,y),fmt(v),18,MUTED,anchor='rm')
    for v in (0,4,8,12,16):
        x=px(v);line(d,[(x,top),(x,bot)],GRID,1)
        txt(d,(x,bot+7),str(v),18,MUTED,anchor='ma')
    for s,c in zip(series,colors):
        pts=[(px(k),py(s[k])) for k in range(n+1)]
        if len(pts)>1:line(d,pts,c,4)
        xx,yy=pts[-1];d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=c)
    if n>0:line(d,[(px(n),top),(px(n),bot)],'#607482',1)
    txt(d,((l+r)/2,y1-8),'Learning iteration',18,MUTED,anchor='ms')

def header(d,t):
    txt(d,(54,30),'GHOST CIRCUITS',21,CYAN,True)
    txt(d,(54,60),'Learning morphology through fluid–body interaction',42,WHITE,True)
    if t<5: sub='A stochastic wake, a compliant fish, and an observer-defined behavioural cost.'
    elif t<32: sub='FPK synthesis  •  Each update changes stiffness and damping, not the active controller.'
    elif t<49: sub='Matched held-out trial  •  Original vs learned morphology  •  Same stochastic wake'
    else: sub='Held-out validation  •  64 independent coherent-wake realisations'
    txt(d,(56,119),sub,25,MUTED)
    line(d,[(54,161),(1866,161)],GRID,2)
def metric(d,x,y,label,left,right,unit,change):
    txt(d,(x,y),label,22,MUTED,True)
    txt(d,(x,y+37),left,42,GOLD,True)
    ww=d.textlength(left,font=font(42,True));txt(d,(x+ww+12,y+40),'→',34,MUTED)
    txt(d,(x+ww+61,y+37),right,42,CYAN,True)
    txt(d,(x,y+94),unit+'   '+change,23,WHITE)
def frame(t):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im);header(d,t)
    if t<5: n=0; simt=t*.25
    elif t<32:
        n=min(16,1+int((t-5)*16/27))
        # During learning, inspect illustrative snapshots of the same held-out
        # seed at a fixed time; a separate slow replay follows.
        simt=2.5
    elif t<49: n=16; simt=min(4,(t-32)/17*4)
    else: n=16; simt=4.
    xL,xR=54,978; boxL=(54,231,942,620);boxR=(978,231,1866,620)
    txt(d,(xL,177),'ORIGINAL MORPHOLOGY',27,GOLD,True)
    txt(d,(xR,177),'ADAPTED MORPHOLOGY',27,CYAN,True)
    txt(d,(942,184),'iteration 0',22,MUTED,anchor='ra')
    txt(d,(1866,184),f'iteration {n}',22,MUTED,anchor='ra')
    e0,r0=tank(d,boxL,0,simt,GOLD,'Original')
    e1,r1=tank(d,boxR,n,simt,CYAN,'Adapted')
    for x,e,r,c in [(xL,e0,r0,GOLD),(xR,e1,r1,CYAN)]:
        txt(d,(x,636),f'Actuator work  {e:.3f} J',26,c,True)
        txt(d,(x+480,638),f'Head error  {r:.3f} m',24,WHITE)
    if t>=49:
        txt(d,(942,640),'OUTSIDE',20,GOLD,True,anchor='ra')
        txt(d,(1866,640),'INSIDE',20,CYAN,True,anchor='ra')
    # Bottom panels: preserve actual iteration index and raw SI values.
    if t<49:
        chart(d,(54,701,638,990),'Expected cost J',[hist[:,1]],[WHITE],[],n,(.20,.245),[.20,.22,.24],lambda v:f'{v:.2f}')
        chart(d,(668,701,1252,990),'Stiffness k (N·m/rad)',hist[:,5:8].T,JOINT,['1','2','3'],n,(.03,.13),[.04,.08,.12],lambda v:f'{v:.2f}')
        chart(d,(1282,701,1866,990),'Damping c (N·m·s/rad)',hist[:,8:11].T,JOINT,['1','2','3'],n,(0,.020),[0,.01,.02],lambda v:f'{v:.2f}')
    else:
        rect(d,(54,701,1866,990),fill='#080D11',outline='#26343B')
        txt(d,(78,721),'HELD-OUT RESULTS  |  64 trials (tanks show one selected trial)',25,WHITE,True)
        metric(d,95,775,'POSITIVE ACTUATOR WORK','0.085','0.059','J','31% less')
        metric(d,712,775,'BEHAVIOURAL COST','0.252','0.202','J-equivalent','20% lower')
        metric(d,1321,775,'STATION-HOLDING SUCCESS','69%','88%','of 64 trials','+19 percentage points')
        txt(d,(96,939),'Same active controller; altered passive mechanical properties.',25,GREEN,True)
    note=('FPK: 12 particles → expected cost → gradient → update k,c  |  Tanks: held-out snapshots at 2.5 s' if 5<=t<32
          else ('Illustrative selected trial  •  simulation time %.2f / 4.00 s'%simt if t<49 else 'Illustrative simulation, not proof of fully passive propulsion or net wake-energy harvesting.'))
    txt(d,(54,1015),note,21,MUTED)
    txt(d,(1866,1015),'FPK  /  MORPHLAB',20,CYAN,True,anchor='ra')
    return im

# Preview key frames before rendering; FFmpeg encodes an editable-friendly MP4.
for t in [3,15,34,48,54]:
    frame(t).save(ROOT/f'preview_fish_{t}.png')
out=ROOT/'ghost_circuits_fish_fpk.mp4'
cmd=['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for k in range(FPS*DURATION):
    p.stdin.write(frame(k/FPS).tobytes())
    if k%(FPS*10)==0: print(f'Rendered {k/FPS:.0f} seconds',flush=True)
p.stdin.close()
if p.wait()!=0: raise RuntimeError('FFmpeg failed')
print(out,flush=True)
