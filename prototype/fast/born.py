"""Makes born_dc.h and born_mx.h: where the text and code models' probabilities and weights start.

    uv run --with numpy python -I fast/born.py

It gathers files that are not in the benchmark (books and documents of lib/, programs and text files of this
system), codes them with builds that write down where each model ended, and averages that. The files under
lib/born/out are kept apart, to check that what is learned holds for others.
"""
import contextlib, glob, io, os, random, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def gather():
    random.seed(5); os.chdir(HERE + '/lib'); O='born/in'; H='born/out'
    os.makedirs(O,exist_ok=True); os.makedirs(H,exist_ok=True)
    def w(d,n,b): open(f'{d}/{n}','wb').write(b)
    bk=sorted(glob.glob('books2/*.txt')); random.shuffle(bk)
    for i,p in enumerate(bk[:16]): b=open(p,'rb').read(); w(O if i<12 else H,f'book{i}',b[20000:20000+700000])
    t=sorted(glob.glob('tech/*')); random.shuffle(t); b=b''.join(open(p,'rb').read()[:60000] for p in t if os.path.isfile(p))
    for i in range(8): w(O if i<6 else H,f'tech{i}',b[i*700000:(i+1)*700000])
    g=[p for p in sorted(glob.glob('progs/*')) if not p.endswith('.r')]
    for i,p in enumerate(g): w(O if i%5 else H,f'prog{i}',open(p,'rb').read())
    ext={'xml':[],'json':[],'svg':[],'py':[],'h':[],'conf':[],'html':[],'js':[],'csv':[],'ids':[],'hwdb':[],'pl':[],'po':[],'desktop':[],'bdf':[],'afm':[],'rules':[]}
    for r in('/usr/share','/usr/lib/python3','/usr/include','/usr/lib/udev'):
        for d,_,fs in os.walk(r):
            if any(k in d.lower() for k in('mozilla','firefox','samba','libreoffice','openoffice','webster','dict')): continue
            for f in fs:
                e=f.rsplit('.',1)[-1]
                if e in ext and len(ext[e])<4000:
                    p=os.path.join(d,f)
                    if os.path.isfile(p) and not os.path.islink(p): ext[e].append(p)
    for e,l in ext.items():
        l.sort(); random.shuffle(l); b=b''
        for p in l:
            try: b+=open(p,'rb').read(40000)
            except OSError: pass
            if len(b)>1400000: break
        if len(b)>200000: w(O,f'x_{e}',b[:500000])
        if len(b)>900000: w(H,f'x_{e}',b[700000:1200000])


def fit_dc(dump):
    RN,LN,RM,LM,NI=352,176,41,66,5
    a=np.fromfile(dump,dtype='<u4'); W=RN+LN+(RM+LM)*16*NI; a=a.reshape(-1,W); print(len(a),'segments',file=sys.stderr)
    c=a[:,:RN+LN]; n=(c&1023).astype(float); p=((c>>10)+.5)/2**22; st=np.log(p/(1-p))
    m=(st*n).sum(0)/(n.sum(0)+4); q=1/(1+np.exp(-m)); P=np.clip((q*65536).round(),256,65280).astype(int)
    w=a[:,RN+LN:].view('<i4').astype(float).reshape(len(a),RM+LM,16,NI); init=np.array([16384]*4+[0.]); d=np.abs(w-init).sum(3)
    wt=np.minimum(d,20000); mean=(w*wt[...,None]).sum((0,2))/(wt.sum((0,2))[:,None]+1e-9); s=wt.sum((0,2)); mean=np.where(s[:,None]>0,mean,init); mean=mean.round().astype(int)
    def arr(t,nm,v): 
        v=list(map(str,v)); return f"static const {t} {nm} = {{\n"+"".join("    "+", ".join(v[i:i+20])+",\n" for i in range(0,len(v),20))+"};\n"
    print("// Where the text coder's probabilities and weights start: the averages of where they ended on other data. Made by born.py.")
    print(arr('uint16_t','BORN_RS[DC_RN]',P[:RN])+arr('uint16_t','BORN_LS[DC_LN]',P[RN:]))
    for nm,x,N in(('BORN_RW',mean[:RM],'DC_RM'),('BORN_LW',mean[RM:],'DC_LM')): print(f"static const int32_t {nm}[{N}][DC_NI] = {{"+", ".join("{"+", ".join(map(str,r))+"}" for r in x)+"};")


def fit_mx(dump):
    a=np.fromfile(dump,dtype='<f4').reshape(-1,(1024+2048)*16).astype(float); print(len(a),'streams',file=sys.stderr)
    w=a[:,:16384].reshape(-1,4,256,16); v=a[:,16384:].reshape(-1,256,8,16)
    dw=np.abs(w-.15).sum(3); dv=np.abs(v-.15).sum(3); dw=np.minimum(dw,1); dv=np.minimum(dv,1)
    W=np.zeros((4,8,16))
    for b in range(8):
        s=slice(1<<b,2<<b); k=dw[:,:,s]; W[:,b]=(w[:,:,s]*k[...,None]).sum((0,2))/(k.sum((0,2))[:,None]+1e-9)
        W[:,b][k.sum((0,2))==0]=.15
    V=(v*dv[...,None]).sum((0,1))/(dv.sum((0,1))[:,None]+1e-9)
    f=lambda r:"{"+", ".join(str(int(round(x*1024))) for x in r)+"}"
    print("// Where the code model's weights start, times 1024: the averages of where they ended on other data. Made by born.py.")
    print("static const int16_t BORN_MW[4][8][16] = {\n"+",\n".join("    {"+",\n     ".join(f(r) for r in q)+"}" for q in W)+"};")
    print("static const int16_t BORN_MV[8][16] = {\n    "+",\n    ".join(f(r) for r in V)+"};")


def train(name, flags, files, fit):
    exe, dump = f'{HERE}/lib/born/train_{name}', f'{HERE}/lib/born/{name}.bin'
    subprocess.run(['cc', '-O3', '-march=native', '-fopenmp', '-DLIBSAIS_OPENMP', '-Ilib/libsais/include', '-w', *flags,
                    'fast.c', 'lib/libsais/src/libsais.c', '-o', exe, '-lzstd', '-lm'], cwd=HERE, check=True)
    open(dump, 'wb').close()
    for f in files:
        subprocess.run([exe, 'c', f, os.devnull], env=dict(os.environ, DC_DUMP=dump, MX_DUMP=dump), check=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fit(dump)
    open(f'{HERE}/born_{name}.h', 'w').write(out.getvalue())


if __name__ == '__main__':
    gather()
    files = sorted(glob.glob(HERE + '/lib/born/in/*'))
    train('dc', ['-DDC_TRAIN', '-DMX_PAYS=0'], files, fit_dc)
    train('mx', ['-DMX_TRAIN', '-DMX_PAYS=92'], [f for f in files if os.path.basename(f)[:2] in ('pr', 'x_')], fit_mx)
