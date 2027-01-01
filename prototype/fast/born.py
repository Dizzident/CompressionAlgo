"""Makes auto.h, born_dc.h and born_ln.h: the automata, and where the predictors' probabilities and weights start.

    uv run --with numpy python -I fast/born.py

It gathers files that are not in the benchmark (books and documents of lib/, programs and text files of this
system), codes them with builds that write down where each predictor ended, and averages that. The files under
lib/born/out are kept apart, to check that what is learned holds for others.
"""
import collections, concurrent.futures, contextlib, glob, io, os, random, re, subprocess, sys, zlib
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


def gather_short(most=32768, every=40):
    """Pieces of text files of all kinds: a few of each package and kind, and one in 40 of those."""
    random.seed(11); at=HERE+'/lib/born/short'; os.makedirs(at,exist_ok=True); per,got,seen,out=collections.Counter(),collections.Counter(),set(),[]
    files=[]
    for r in ('/usr/share','/usr/lib','/usr/include','/usr/src'):
        for d,ds,fs in os.walk(r): ds.sort(); files+=[os.path.join(d,f) for f in fs]
    random.shuffle(files)
    for p in files:
        q=p.split('/'); pack='/'.join(q[:5 if q[2]=='lib' else 4]); kind=os.path.splitext(p)[1].lower()[:6]
        try:
            if os.path.islink(p) or not 400<os.path.getsize(p)<3_000_000 or per[pack,kind]>=12 or got[kind]>=260: continue
            b=open(p,'rb').read()
        except OSError: continue
        if b'\0' in b[:4096] or sum(c>126 or (c<32 and c not in (9,10,13)) for c in b[:4096])>400: continue
        i=random.randrange(max(1,len(b)-most)) if len(b)>most else 0; b=b[i:i+most]
        if b in seen: continue
        seen.add(b); per[pack,kind]+=1; got[kind]+=1
        if len(seen)%every==1: out.append(f'{at}/{len(seen):05d}'); open(out[-1],'wb').write(b)
    return out


def gather_binary(size=98304, without=()):
    """Pieces of this system's programs, firmware and other binary files, a few of each maker or kind, unless they are packed, or among the files of `without`."""
    random.seed(17); at = HERE + '/lib/born/binary'; os.makedirs(at, exist_ok=True); known = {open(p, 'rb').read(1 << 16) for p in without}; out = []
    groups = collections.defaultdict(list)
    for p in glob.glob('/usr/lib/firmware/**/*.zst', recursive=True): groups['fw-' + p.split('/')[4] if p.count('/') > 4 else 'fw'].append(p)
    for kind, where in dict(pyc='/usr/lib/python3*/**/*.pyc', mo='/usr/share/locale/*/LC_MESSAGES/*.mo', ttf='/usr/share/fonts/**/*.ttf', otf='/usr/share/fonts/**/*.otf', ko='/usr/lib/modules/*/kernel/**/*.ko.zst',
                            a='/usr/lib/*.a', so='/usr/lib/*.so.*', so32='/usr/lib32/*.so.*', bin='/usr/bin/*', cursor='/usr/share/icons/**/cursors/*', gresource='/usr/share/**/*.gresource', qm='/usr/share/**/*.qm',
                            typelib='/usr/lib/girepository-1.0/*.typelib', wasm='/usr/**/*.wasm', dll='/usr/lib/wine/*-windows/*.dll', icc='/usr/share/**/*.icc', dat='/usr/share/**/*.dat', tzif='/usr/share/zoneinfo/*/*').items():
        groups[kind] = glob.glob(where, recursive=True)
    for kind, files in sorted(groups.items()):
        files.sort(); random.shuffle(files); got = 0
        for p in files[:40]:
            if os.path.islink(p) or not os.path.isfile(p) or not 20000 < os.path.getsize(p) < 6_000_000: continue
            b = subprocess.run(['zstd', '-dcq', p], capture_output=True).stdout if p.endswith('.zst') else open(p, 'rb').read()
            if len(b) < 40000 or b[:1 << 16] in known: continue
            i = random.randrange(max(1, len(b) - size)) & ~4095; b = b[i:i + size]
            if not .15 < len(zlib.compress(b, 6)) / len(b) < .85: continue
            out.append(f'{at}/{kind}{got}'); open(out[-1], 'wb').write(b); got += 1
            if got == (8 if kind in ('fw', 'ko', 'so', 'dll', 'bin', 'pyc') else 3): break
    return out


def gather_pictures(most=150, without=()):
    """Drawn pictures of this system as plain rows of pixels: with up to 256 colors as their numbers, with more as they are. Two of each folder, and none among the files of `without`."""
    from PIL import Image                                # of the system's Python
    random.seed(23); at = HERE + '/lib/born/pictures'; os.makedirs(at, exist_ok=True); known = {open(p, 'rb').read() for p in without}; folders = collections.defaultdict(list); out = ([], [])
    for r in ('/usr/share', '/usr/lib', '/opt'):
        for d, _, fs in os.walk(r): folders[d] += [os.path.join(d, f) for f in fs if f.lower().endswith(('.png', '.gif'))]
    order = sorted(folders); random.shuffle(order)
    for d in order:
        got = 0
        for p in random.sample(folders[d], min(12, len(folders[d]))):
            if got == 2 or min(map(len, out)) == most: break
            try:
                if os.path.islink(p) or os.path.getsize(p) < 1500: continue
                im = Image.open(p); w, h = im.size
                if im.mode not in ('P', 'L', 'RGB', 'RGBA') or not 32768 <= w * h * len(im.getbands()) <= 1_500_000: continue
                im.load()
            except Exception: continue
            b, many = im.tobytes(), 0
            if len(im.mode) > 2:
                a = np.asarray(im).reshape(w * h, -1).astype(np.uint32); colors, first, number = np.unique(sum(a[:, k] << 8 * k for k in range(a.shape[1])), return_index=True, return_inverse=True)
                many = len(colors) > 256
                if not many: b = np.argsort(np.argsort(first))[number].astype(np.uint8).tobytes()
            if b in known or len(out[many]) >= most or len(b) < 32768: continue
            known.add(b); out[many].append(f'{at}/{"many" if many else "few"}{len(out[many])}'); open(out[many][-1], 'wb').write(b); got += 1
    return out[0] + out[1]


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


def fit_ln(dump, lists_of=(*range(7), 0, 1)):
    """The starts of the predictor of lastcm.h, for each of its lists (the two of opinion.h begin as others do, see again()): the averages of where its weights and probabilities ended, or else where they began."""
    began = np.zeros((534, 16)); began[:56] = [2700] * 8 + [1300] * 8; began[56:72] = .25; began[72:108] = began[144] = [3000] * 8 + [-2000] * 8
    began[108:144, 1:3] = .15; began[145:401] = began[401:470] = 45000; began[470:] = 50000
    began[145:401, 0] = [min(65535, 65536 * (1 - 1 / (2.2 + (r >> 1) * (.7 if r & 1 else 2)))) for _ in range(8) for r in range(32)]
    began[470:, 0] = [65536 * (1 - 1 / (2.5 + (r >> 1 & 7))) for r in range(64)]
    m = []
    for k in lists_of:
        a = np.fromfile(f'{dump}{k}', dtype='<f8').reshape(-1, 534, 17); print(len(a), 'streams with list', k, file=sys.stderr)
        a = a.sum(0); n = a[:, 16:]
        m.append(np.where(n > 0, a[:, :16] / np.maximum(n, 1), began))
    f = lambda r, k, by=1: '{' + ','.join(str(int(round(x * by))) for x in r[:k]) + '}'
    rows = lambda s, k, by=1: '{' + ',\n '.join(f(r, k, by) for r in s) + '}'
    lists = lambda one: '{' + ',\n '.join(one(x) for x in m) + '};'
    print("// Where the predictor of lastcm.h starts, for each list of contexts: averages of where it ended on files that are in no test. Made by born.py.")
    print("static const int16_t BORN_NW[9][56][16] __attribute__((aligned(32))) = " + lists(lambda x: rows(x[:56], 16)))
    print("static const int16_t BORN_NV[9][16][4] = " + lists(lambda x: rows(x[56:72], 4, 4096)))
    print("static const int16_t BORN_NA[9][36][16] __attribute__((aligned(32))) = " + lists(lambda x: rows(x[72:108], 16)))
    print("static const int16_t BORN_NB[9][36][3] = " + lists(lambda x: rows(x[108:144], 3, 4096)))
    print("static const int16_t BORN_NA1[9][16] __attribute__((aligned(32))) = " + lists(lambda x: f(x[144], 16)))
    print("static const uint16_t BORN_NR[9][8][32][3] = " + lists(lambda x: '{' + ',\n '.join(rows(x[145 + 32 * k:177 + 32 * k], 3) for k in range(8)) + '}'))
    print("static const uint16_t BORN_NT[9][64][3] = " + lists(lambda x: rows(x[470:], 3)))
    print("static const uint16_t BORN_NH[9][69] = " + lists(lambda x: f(x[401:470, 0], 69)))


def build(exe, flags):
    subprocess.run(['cc', '-O3', '-march=native', '-fopenmp', '-DLIBSAIS_OPENMP', '-Ilib/libsais/include', '-w', *flags,
                    'fast.c', 'lib/libsais/src/libsais.c', '-o', exe, '-lzstd', '-lm'], cwd=HERE, check=True)


def train(name, flags, files, fit):
    exe, dump = f'{HERE}/lib/born/train_{name}', f'{HERE}/lib/born/{name}.bin'
    build(exe, flags)
    for k in ('', *range(7)): open(f'{dump}{k}', 'wb').close()
    for f in files:
        subprocess.run([exe, 'c', f, os.devnull], env=dict(os.environ, DC_DUMP=dump, LN_DUMP=dump), check=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fit(dump)
    open(f'{HERE}/born_{name}.h', 'w').write(out.getvalue())


def gather_small(most=1400):
    """Files of 5 to 130 KB of this system, a few of each kind: what short data is like."""
    random.seed(12); kinds = collections.defaultdict(list)
    for r in ('/usr/lib', '/usr/share', '/usr/bin', '/usr/include'):
        for d, ds, fs in os.walk(r):
            ds.sort()
            for f in sorted(fs)[:60]:
                p = os.path.join(d, f)
                if os.path.isfile(p) and not os.path.islink(p) and os.access(p, os.R_OK) and 5000 <= os.path.getsize(p) <= 130000: kinds[os.path.splitext(f)[1].lower()].append(p)
    out = []
    for k in sorted(kinds, key=lambda k: (-len(kinds[k]), k)):
        if k in ('.png', '.jpg', '.gz', '.xz', '.zst', '.bz2', '.br', '.gif', '.webp', '.svgz', '.zip', '.ogg', '.oga', '.mp3', '.flac', '.woff', '.woff2'): continue
        n = len(kinds[k]); out += random.sample(kinds[k], min(n, 40 if n > 1500 else 25 if n > 400 else 10 if n > 40 else 4))
        if len(out) >= most: break
    return out


def again(files, rounds):
    """Starts where the lists end on short files, so many times over. What counts is restored data, since that was coded by the way that won, and once."""
    exe, at = HERE + '/lib/born/train_again', HERE + '/lib/born/again'
    os.makedirs(at, exist_ok=True)
    for _ in range(rounds):
        build(exe, ['-DLN_TRAIN'])
        def one(a):
            k, f = a; e = dict(os.environ, OMP_NUM_THREADS='1', LN_AGAIN='1')
            subprocess.run([exe, 'c', f, f'{at}/{k}.z'], env=e, check=True, capture_output=True)
            subprocess.run([exe, 'd', f'{at}/{k}.z', os.devnull], env=dict(e, LN_DUMP=f'{at}/{k}.'), check=True, capture_output=True)
            r = {}
            for i in range(9):
                if os.path.exists(f'{at}/{k}.{i}'):
                    with open(f'{at}/{k}.{i}', 'rb') as h: r[i] = h.read()
                    os.unlink(f'{at}/{k}.{i}')
            os.unlink(f'{at}/{k}.z')
            return r
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count() // 2) as ex: got = list(ex.map(one, enumerate(files)))
        with open(HERE + '/born_ln.h') as h: before = rows_of(h.read())
        for i in range(9):
            with open(f'{at}/all{i}', 'wb') as h: h.write(b''.join(r.get(i, b'') for r in got))
        out = io.StringIO()
        with contextlib.redirect_stdout(out): fit_ln(at + '/all', range(9))
        now = rows_of(out.getvalue())
        for name in now:                                             # the lists for pictures stay: short files have hardly any
            now[name][5:7] = before[name][5:7]
        with open(HERE + '/born_ln.h', 'w') as h:
            h.write(out.getvalue()[:out.getvalue().index('\n')] + '\n' + ''.join(f'{head(out.getvalue(), name)}{{' + ',\n '.join(r) + '};\n' for name, r in now.items()))


def head(text, name):
    return re.search(r'static const \w+ ' + name + r'\[.*?= ', text)[0]


def rows_of(text):
    """The rows of each table: one for each list."""
    tables = {}
    for t in re.finditer(r'static const \w+ (BORN_\w+)\[.*?= \{', text):
        rows, deep, at = [], 0, t.end()
        while deep or text[at] != '}':
            if text[at] == '{':
                if not deep: first = at
                deep += 1
            elif text[at] == '}':
                deep -= 1
                if not deep: rows.append(text[first:at + 1])
            at += 1
        tables[t[1]] = rows
    return tables


def streams(files):
    """What the text path hands to its last stage for each file: words as codes, and so on."""
    where, exe, out = HERE + '/lib/born/streams', HERE + '/lib/born/train_streams', []
    os.makedirs(where, exist_ok=True)
    build(exe, ['-DLN_TRAIN', '-DTK_PAYS=10000', '-DTK_LAST=0', '-DLN_PAYS=10000', '-DLN_FAR=10000'])
    for f in files:
        out.append(f'{where}/{os.path.basename(f)}')
        open(out[-1], 'wb').close()
        subprocess.run([exe, 'c', f, os.devnull], env=dict(os.environ, LN_STREAM=out[-1]), check=True, stdout=subprocess.DEVNULL)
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
    short = gather_short()
    files = sorted(glob.glob(HERE + '/lib/born/in/*'))
    programs, others = ([f for f in files if os.path.basename(f).startswith(k)] for k in ('pr', 'x_'))
    texts = [f for f in files if os.path.basename(f).startswith(('book', 'tech')) or os.path.basename(f)[2:] in ('h', 'html', 'js', 'py', 'conf', 'xml', 'po')]
    # each step uses what the ones before it made
    train('dc', ['-DDC_TRAIN', '-DTK_PAYS=0', '-DLN_PAYS=0'], files, fit_dc)
    code = streams(programs + sorted(glob.glob(HERE + '/lib/born/in32/*')))   # as the predictor sees it, with absolute addresses
    automata([(code + others, 30), (code, 25), (streams(texts), 30)])
    train('ln', ['-DLN_TRAIN', '-DLN_UNBORN', '-DTK_PAYS=10000', '-DTK_LAST=0', '-DLN_PAYS=10000', '-DLN_FAR=10000'], others + short + gather_binary() + gather_pictures(), fit_ln)
    again(gather_small(), 16)
