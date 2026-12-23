"""Makes auto.h, born_dc.h, born_mx.h and born_tx.h: the automata, and where the models' probabilities and weights start.

    uv run --with numpy python -I fast/born.py

It gathers files that are not in the benchmark (books and documents of lib/, programs and text files of this
system), codes them with builds that write down where each model ended, and averages that. The files under
lib/born/out are kept apart, to check that what is learned holds for others.
"""
import contextlib, glob, io, os, random, re, subprocess, sys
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

    # 32-bit code, of Linux libraries and of Wine's: the middle of each one's code section
    random.seed(11); os.makedirs('born/in32',exist_ok=True)
    def code(f):
        o=subprocess.run(['objdump','-h',f],capture_output=True,text=True).stdout
        return max([(int(m[2],16),int(m[3],16)) for m in re.finditer(r'^\s*\d+ (\S+)\s+([0-9a-f]{8})\s+\S+\s+\S+\s+([0-9a-f]{8})',o,re.M) if m[1]=='.text'],default=(0,0))
    for tag,where in(('elf','/usr/lib32/*.so*'),('pe','/usr/lib/wine/i386-windows/*.dll')):
        c=sorted((f,*code(f)) for f in {os.path.realpath(p) for p in glob.glob(where)} if os.path.isfile(f)); c=[x for x in c if x[1]>=150000]; random.shuffle(c)
        for i,(f,n,at) in enumerate(c[:14]): k=min(n,393216); w('born/in32',f'{tag}{i}',open(f,'rb').read()[at+(n-k)//2:at+(n-k)//2+k])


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


def fit_code(dump, n, start_w, start_v, name, what):
    """The starts of a code model's first two sets of weights, over n inputs, from where they ended."""
    a=np.fromfile(dump,dtype='<f4').reshape(-1,(1024+2048)*n).astype(float); print(len(a),'streams',file=sys.stderr)
    w=a[:,:1024*n].reshape(-1,4,256,n); v=a[:,1024*n:].reshape(-1,256,8,n)
    dw,dv=(np.minimum(np.abs(x-at).sum(3),1) for x,at in ((w,start_w),(v,start_v)))   # those never used are where they began
    W=np.zeros((4,8,n))
    for b in range(8):
        s=slice(1<<b,2<<b); k=dw[:,:,s]; W[:,b]=(w[:,:,s]*k[...,None]).sum((0,2))/(k.sum((0,2))[:,None]+1e-9)
        W[:,b][k.sum((0,2))==0]=start_w
    V=(v*dv[...,None]).sum((0,1))/(dv.sum((0,1))[:,None]+1e-9)
    f=lambda r:"{"+", ".join(str(int(round(x*1024))) for x in r)+"}"
    print(f"// Where the {what} model's weights start, times 1024: the averages of where they ended on other data. Made by born.py.")
    print(f"static const int16_t BORN_{name}W[4][8][{n}] = {{\n"+",\n".join("    {"+",\n     ".join(f(r) for r in q)+"}" for q in W)+"};")
    print(f"static const int16_t BORN_{name}V[8][{n}] = {{\n    "+",\n    ".join(f(r) for r in V)+"};")


def fit_mx(dump): fit_code(dump, 16, .15, .15, 'M', 'code')
def fit_tx(dump): fit_code(dump, 8, .2, .1, 'T', 'slim')


def build(exe, flags):
    subprocess.run(['cc', '-O3', '-march=native', '-fopenmp', '-DLIBSAIS_OPENMP', '-Ilib/libsais/include', '-w', *flags,
                    'fast.c', 'lib/libsais/src/libsais.c', '-o', exe, '-lzstd', '-lm'], cwd=HERE, check=True)


def train(name, flags, files, fit):
    exe, dump = f'{HERE}/lib/born/train_{name}', f'{HERE}/lib/born/{name}.bin'
    build(exe, flags)
    open(dump, 'wb').close()
    for f in files:
        subprocess.run([exe, 'c', f, os.devnull], env=dict(os.environ, DC_DUMP=dump, MX_DUMP=dump, TX_DUMP=dump), check=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fit(dump)
    open(f'{HERE}/born_{name}.h', 'w').write(out.getvalue())


def streams(files):
    """What the text path hands to its last stage for each file: words as codes, and so on."""
    where, exe, out = HERE + '/lib/born/streams', HERE + '/lib/born/train_streams', []
    os.makedirs(where, exist_ok=True)
    build(exe, ['-DTX_TRAIN', '-DTX_PAYS=0'])
    for f in files:
        out.append(f'{where}/{os.path.basename(f)}')
        open(out[-1], 'wb').close()
        subprocess.run([exe, 'c', f, os.devnull], env=dict(os.environ, TX_STREAM=out[-1]), check=True, stdout=subprocess.DEVNULL)
    return [f for f in out if os.path.getsize(f)]


def automata(kinds):
    """auto.h, with an automaton for each list of files and number of rounds."""
    exe = HERE + '/lib/born/automaton'
    subprocess.run(['cc', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-w', 'automaton.c', '-o', exe, '-lm'], cwd=HERE, check=True)
    out = ('// Automata of 256 states: a row for each state, with the next state for each byte. Made by born.py with automaton.c,\n'
           '// from programs, text files and books; none is in the benchmark. The third is for text whose words are codes.\n'
           'static const char AUTO_HEX[][65536 * 2 + 1] = {\n')
    for files, rounds in kinds:
        out += subprocess.run([exe, '8', str(rounds), *files], check=True, stdout=subprocess.PIPE, text=True).stdout + '    ,\n'
    open(HERE + '/auto.h', 'w').write(out + '};\n')


if __name__ == '__main__':
    gather()
    files = sorted(glob.glob(HERE + '/lib/born/in/*'))
    programs, others = ([f for f in files if os.path.basename(f).startswith(k)] for k in ('pr', 'x_'))
    texts = [f for f in files if os.path.basename(f).startswith(('book', 'tech')) or os.path.basename(f)[2:] in ('h', 'html', 'js', 'py', 'conf', 'xml', 'po')]
    # each step uses what the ones before it made
    train('dc', ['-DDC_TRAIN', '-DTX_PAYS=0'], files, fit_dc)
    code = streams(programs + sorted(glob.glob(HERE + '/lib/born/in32/*')))   # as the model sees it, with absolute addresses
    automata([(code + others, 30), (code, 25), (streams(texts), 30)])
    train('mx', ['-DMX_TRAIN', '-DTX_PAYS=10000', '-DTX_FAR=10000', '-DMX_PAYS=10000'], programs + others, fit_mx)
    train('tx', ['-DTX_TRAIN', '-DTX_UNBORN', '-DTX_PAYS=10000', '-DTX_FAR=10000', '-DMX_PAYS=0'], texts, fit_tx)
