"""Run with sage mismatch-both.sage; add --plot-only to reuse saved data.
Both WZ protocols share identical input updates, direct and auxiliary packets,
and budget. Nonauxiliary dithers are independent and uniform on their fine cells.
The plotted markers are ratios of the two MSEs averaged over all replications.
The mean of per-instance paired ratios is also retained for reproducibility.
"""
import sys as sy
import csv, math
from pathlib import Path
import numpy as np

K,M,H,DRAWS,SEED = 20r,64r,12r,50r,20261126r
LEVELS = [.1r,.25r,.5r,.75r,.8r,1.r,1.5r,2.r]
sqrt3=math.sqrt(3.r)
u0=1.r/8.r
a=(1.r-.9r**5r)*u0
ra=9.r/(2.r*math.sqrt(13.r))
sa=a/48.r
sd=.675r*a
eps=sa/sqrt3
sigma2=5.r/72.r
base=Path(sy.argv[0]).resolve().parent

def rng(*indices):
    return np.random.default_rng(np.random.SeedSequence([SEED]+list(indices)))

def lattice(p,q):
    # p+q omega, omega=(-1+i sqrt(3))/2
    return np.stack((p-.5r*q,sqrt3*.5r*q),axis=-1r)

def nearest(v):
    x,y=v[...,0r],v[...,1r]
    q=np.floor(2.r*y/sqrt3).astype(np.int64)
    p=np.floor(x+.5r*q+.5r).astype(np.int64)
    p1=np.floor(x+.5r*(q+1r)+.5r).astype(np.int64)
    lower=lattice(p,q)
    upper=lattice(p1,q+1r)
    flag=np.sum((v-upper)**2r,axis=-1r)<np.sum((v-lower)**2r,axis=-1r)
    return np.where(flag,p1,p),q+flag

def dithers(shape,r):
    # Rejection from rectangle containing the hexagonal Voronoi cell.
    n=int(np.prod(shape))
    out=np.empty((n,2r))
    inds=np.arange(n)
    while len(inds):
        x=r.random(len(inds))-.5r
        y=(2.r*r.random(len(inds))-1.r)/sqrt3
        ok=np.abs(x)+sqrt3*np.abs(y)<=1.r
        out[inds[ok],0r]=x[ok]; out[inds[ok],1r]=y[ok]
        inds=inds[~ok]
    return out.reshape(tuple(shape)+(2r,))

def wire(digits,radix):
    """Pack each last-axis row into a fixed-length, byte-padded packet and unpack."""
    shape=digits.shape
    n=shape[-1r]
    size=((radix**n-1r).bit_length()+7r)//8r
    rec=np.empty(shape,dtype=np.int64)
    out=rec.reshape(-1r,n)
    total=0r
    assert np.all((digits>=0r)&(digits<radix))
    for j,row in enumerate(digits.reshape(-1r,n)):
        z=0r
        for value in row.tolist(): z=z*radix+value
        packet=z.to_bytes(size,'big')
        total+=len(packet)*8r
        z=int.from_bytes(packet,'big')
        for i in range(n-1r,-1r,-1r):
            z,out[j,i]=divmod(z,radix)
        assert z==0r
    assert np.array_equal(rec,digits)
    return rec,total

shell=[(p,q) for p in range(-3r,4r) for q in range(-3r,4r) if p*p-p*q+q*q<=4r]
assert len(shell)==19r and 1.r/.675r+2.r/sqrt3<math.sqrt(7.r)
assert 2.r/sqrt3*(48.r+2.r/sqrt3)<58.r
code=np.full((7r,7r),-1r,dtype=np.int64)
for codeword,(p,q) in enumerate(shell): code[p+3r,q+3r]=codeword
shell=np.array(shell)

def direct(x,uu):
    p,q=nearest(x/sd+uu)
    labels=code[p+3r,q+3r]
    assert np.min(labels)>=0r
    digit,bits=wire(labels,19r)
    ij=shell[digit]
    return sd*(lattice(ij[...,0r],ij[...,1r])-uu),bits

def helper(x,uu):
    p,q=nearest(x/sa+uu)
    coord=np.stack((p,q),axis=-1r).reshape(DRAWS,2r*M)
    ix,bits=wire(coord+58r,117r)
    ij=ix.reshape(DRAWS,M,2r)-58r
    rec=sa*(lattice(ij[...,0r],ij[...,1r])-uu)
    assert np.max(np.linalg.norm(rec-x,axis=-1r))<=eps+1.e-13r
    return rec,bits

def wz(x,y,theta,uu):
    p,q=nearest(x/theta+uu)
    labels,bits=wire((p-4r*q)%13r,13r)
    b=lattice(labels,np.zeros_like(labels))
    z=y[:,None,:,:]/theta+uu-b
    # Divide by alpha=4+omega; nearest point; multiply by alpha.
    A,B=3.5r,sqrt3*.5r
    v=np.stack(((A*z[...,0r]+B*z[...,1r])/13r,
                (A*z[...,1r]-B*z[...,0r])/13r),axis=-1r)
    kp,kq=nearest(v); coarse=lattice(4r*kp-kq,kp+3r*kq)
    out=theta*(b+coarse-uu)
    assert np.max(np.abs(out-theta*(lattice(p,q)-uu)))<1.e-12r
    return out,bits

def make_data(phase,offset,level):
    angle=phase[None,:]+(2.r*math.asin(level/2.r))*offset
    target=u0*np.stack((np.cos(angle),np.sin(angle)),axis=-1r)
    w=np.zeros((K,M,2r))
    for j in range(5r): w-=.1r*(w-target)
    assert np.max(np.abs(np.linalg.norm(w,axis=-1r)-a))<1.e-13r
    assert np.max(np.linalg.norm(w-w[0r],axis=-1r))<=level*a+1.e-13r
    return w

def mse(agg,x):
    return float(np.mean(np.sum((agg-np.mean(x,axis=0r))**2r,axis=(1r,2r))))

def savecsv(name,rows):
    with (base/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0r]))
        wr.writeheader(); wr.writerows(rows)

def gaussian_wz(x,y,theta,uu):
    # A coset label is p+5q mod 13. The coarse basis vectors (3,2),(-2,3)
    # both map to zero, and their determinant is 13. Thus the kernel is
    # exactly (3+2i)Z[i]. The integer label (b,0) represents its coset.
    v=x/theta+uu
    ij=np.floor(v+.5r).astype(np.int64)
    digits,bits=wire((ij[...,0r]+5r*ij[...,1r])%13r,13r)
    b=np.stack((digits,np.zeros_like(digits)),axis=-1r)
    diff=y[:,None,:,:]/theta+uu-b
    p=np.floor((3r*diff[...,0r]+2r*diff[...,1r])/13r+.5r).astype(np.int64)
    q=np.floor((-2r*diff[...,0r]+3r*diff[...,1r])/13r+.5r).astype(np.int64)
    cp=np.stack((3r*p-2r*q,2r*p+3r*q),axis=-1r)
    assert np.array_equal(b+cp,ij)
    return theta*(b+cp-uu), bits

rg=4.r/math.sqrt(13.r)
def expected(level,family):
    g=(family=='gaussian')
    th=1.1r*(level*a+eps)/(rg if g else ra)
    return (sa*sa+19r*th*th*((1.r/12r)/sigma2 if g else 1.r))/(K*sd*sd)

def cutoff(family):
    g=(family=='gaussian')
    return (rg if g else ra)/1.1r*math.sqrt((K*.675r**2r-(1.r/48r)**2r)/(19r*((1.r/12r)/sigma2 if g else 1.r)))-1.r/(48r*sqrt3)

def run():
    detail=[]
    for h in range(H):
        print('Independent instance %d/%d'%(h+1r,H),flush=True)
        rr=rng(1r,h)
        phase=rr.uniform(-math.pi,math.pi,M)
        offset=rr.uniform(-1.r,1.r,(K,M)); offset[0r,:]=0.r
        ud=dithers((DRAWS,K,M),rng(2r,h))
        ua=dithers((DRAWS,M),rng(3r,h))
        uw=dithers((DRAWS,K-1r,M),rng(4r,h))
        ug=rng(5r,h).random((DRAWS,K-1r,M,2r))-.5r
        for level in LEVELS:
            x=make_data(phase,offset,level)
            y,abit=helper(x[0r],ua)
            direct_rec,dbit=direct(x,ud)
            ed=mse(np.mean(direct_rec,axis=1r),x)
            for family,fn,radius,noise in [('eisenstein',wz,ra,uw),('gaussian',gaussian_wz,rg,ug)]:
                theta=1.1r*(level*a+eps)/radius
                w,wbit=fn(x[1r:],y,theta,noise)
                assert dbit==wbit+abit==DRAWS*5440r
                assert abit==DRAWS*880r and wbit==DRAWS*19r*240r
                em=mse((np.sum(w,axis=1r)+y)/K,x)
                detail.append(dict(instance=h+1r,delta_over_a=level,family=family,wz_mse=em,
                    direct_mse=ed,paired_ratio=em/ed,theory_ratio=expected(level,family),
                    total_bits=dbit//DRAWS,auxiliary_bits=abit//DRAWS))
    savecsv('mismatch-both-instances.csv',detail)
    summ=[]
    for family in ['eisenstein','gaussian']:
        for level in LEVELS:
            rows=[r for r in detail if r['delta_over_a']==level and r['family']==family]
            direct_mean=float(np.mean([r['direct_mse'] for r in rows]))
            wz_mean=float(np.mean([r['wz_mse'] for r in rows]))
            mean_paired=float(np.mean([r['paired_ratio'] for r in rows]))
            summ.append(dict(delta_over_a=level,family=family,ratio_of_mses=wz_mean/direct_mean,
                mean_paired_ratio=mean_paired,theory_ratio=expected(level,family),
                direct_mse=direct_mean,wz_mse=wz_mean))
    savecsv('mismatch-both-summary.csv',summ)
    draw_figure(summ)

def draw_figure(summ):
    G=line([(.09r,1.r),(2.04r,1.r)],rgbcolor=(.42r,.42r,.42r),linestyle=':',thickness=1.1r)
    for family,label,col,style,mark in [
            ('eisenstein','Eisenstein',(.11r,.29r,.43r),'-','o'),
            ('gaussian','Gaussian',(.54r,.23r,.08r),'--','s')]:
        xx=np.linspace(.1r,2.r,200r)
        G+=line([(float(x),expected(float(x),family)) for x in xx],rgbcolor=col,linestyle=style,
                thickness=1.4r,legend_label=label)
        coords=[(float(r['delta_over_a']),float(r['ratio_of_mses'])) for r in summ if r['family']==family]
        G+=line(coords,rgbcolor=col,marker=mark,markersize=3.2r,linestyle='None')
    G.set_legend_options(loc='lower right',font_size=8,shadow=False,handlelength=2.1r)
    import matplotlib as mpl
    mpl.rcParams['pdf.fonttype']=42r
    G.save(str(base/'mismatch-both.pdf'),fig_tight=True,figsize=[3.45r,2.12r],frame=True,axes=False,
           axes_labels=[r'$\Delta/a$',r'$\mathrm{MSE}_{\rm WZ}/\mathrm{MSE}_{\rm direct}$'],
           scale='semilogy',ymin=.01r,ymax=14.r,xmin=.05r,xmax=2.07r,fontsize=8)
    for family in ['eisenstein','gaussian']:
        xx=cutoff(family)
        assert abs(expected(xx,family)-1.r)<1.e-12r
        print(family,'crossover',xx)
    print('Outputs written to',base,flush=True)

if sy.argv[1:] == ['--plot-only']:
    with (base/'mismatch-both-summary.csv').open(newline='') as f:
        draw_figure(list(csv.DictReader(f)))
elif not sy.argv[1:]:
    run()
else:
    raise SystemExit('Usage: sage mismatch-both.sage [--plot-only]')
