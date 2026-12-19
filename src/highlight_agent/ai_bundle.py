"""Pinned Linux x86-64 AI wheels for the optional Python 3.12 installer.

No index resolution, source builds, model initialization or weight-manager downloads.
The TransNetV2 distribution itself is self-contained. WeMM and ViCLIP snapshots
are still installed separately from the UI. Only prepare() can use the network.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import os
from pathlib import Path
import runpy
import shutil
import ssl
import subprocess
import sys
import tempfile
from threading import Event
import time
from urllib.parse import quote
import zipfile

from . import bootstrap as boot
from . import weight_manager as wm


# SHA-256 and files.pythonhosted.org/packages/ paths from PyPI release metadata.
# Reuse the editor lock for identical versions, NOT its NumPy/Pillow/Hub in WeMM.
_SHARED = """
a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c 43/e3/7d92a15f894aa0c9c4b49b8ee9ac9850d6e63b03c9c32c0367a13ae62209/mpmath-1.3.0-py3-none-any.whl
e3fd2c13a7814cee3746340d8d7f8598a67f16a58bf47fb7f8793fab6efca1b0 7e/cd/fe58041e9011f307c490e3e17dd48cc516448f7c698a3f2d9d9d65d7e6a8/networkx-3.7-py3-none-any.whl
e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5 a2/09/77d55d46fd61b4a135c444fc97158ef34a095e5681d0a6c10b75bf356191/sympy-1.14.0-py3-none-any.whl
"""

_WORKER = """
180885b6d7b05a19dc2dd6f722c5ce930f615e81e9e5f79d3ca910ddb9e6859e 29/8e/d77aa769cf76472ede10e73e5c27ed22587ff12091fdd7408bc390f41af7/accelerate-1.16.0-py3-none-any.whl
c1453022f490d2459a11819d83ad1d586e9ff65a12ac3e705ffebd46d3685dcf b1/db/dceb9dd5b231e1da801793f8acc9f3c52a7e1afe40bb1aae37e02b0faad5/cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
04e434b06e100eddbce9a6e817d72693a7884b10a79bd67ab48080d5c07eb899 fc/16/963096d224b80909432dc16561a615fd33d2d13beef3ce4c63fa25e40867/huggingface_hub-1.33.0-py3-none-any.whl
fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249 8c/3d/1e1db36cfd41f895d266b103df00ca5b3cbe965184df824dec5c08c6b803/numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
78cb2c6865a35ab8ff8b75fd122f6033b92a62c82801110e48ddd6c936a45d91 84/21/a35af28dcc61f37ed850a2d64c65c701321dfbf25085e469d5559360cbbf/pillow-12.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9 b5/70/5d8df3b09e25bce090399cf48e452d25c935ab72dad19406c77f4e828045/psutil-7.2.2-cp36-abi3-manylinux2010_x86_64.manylinux_2_12_x86_64.manylinux_2_28_x86_64.whl
a076f3f489b39b43ed13563a1dafe42447445bec2e294154ec5c57fcdda4c85e b6/ae/315bbeee126a769cbde43cf4908acb4b40408d8bf8bbf334dd7368d8dadf/pycparser-3.12-py3-none-any.whl
dd1e49a1e6739678cf4769f1976e6795171313747e0210308da7a722b570b04b aa/c3/b3577bec897034d69596968beffa047ac058c972709f2a8f4e0941293245/regex-2026.12.10-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
fd6f3f93c9a0a7cc2788ee63fb763353d4bd2e89b0751bc78fcf7dda00bea774 28/50/f203ff3a3ddfe19308efc83c5a3a29ed02bf786732ec35e68bf9162f3365/safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
f55fa87b6c612ecd6b058f167c53231b1d14e412efe361d3d6e38b3631c73218 df/64/ff35eb9e54894cf471ff4716abd3c81eb0a0626869217ce3e6ba4ccf17d7/scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
1e38bac1853412871318e82a1ba69a8be677619b56025bbfcccdb41b6cafe82d 7b/a2/70fd4432b924684c372df8b0a45708c36c057ef3596c9eb53e0a806b980b/soundfile-0.14.0-py2.py3-none-manylinux_2_28_x86_64.whl
369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67 2e/76/932be4b50ef6ccedf9d3c6639b056a967a86258c6d9200643f01269211ca/tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
9ecaf243dc45bee11a7d93f8caf03746accc0cb069181bbf4ad8566c53e854b4 4e/93/79754b0ca486e556c2b95d4f5afc66aaf4b260694f3d6e1b51da2d036691/transformers-5.2.0-py3-none-any.whl
d5d7ee1ee2834d5020c7c616ed5e0d0f29b9a4b1dd283bdebae198ec09778d0e a7/24/5480c20380dfd18cf33d14784096dca45a24eae6102e91d49a718d3b6855/typer_slim-0.24.0-py3-none-any.whl
"""

_TRANSNET = """
ac441a0404e053f8b6a1113a77c0f452f1cfc62f6344a769475ffdc0f56c23c5 d7/0c/56be52741f75bad4dc6555991fabd2e07b432d333da82c11ad701123888a/ffmpeg_python-0.2.0-py3-none-any.whl
929292d34f5872e70396626ef385ec22355a1fae8ad29e1a734c3e43f9fbc216 da/71/ae30dadffc90b9006d77af76b393cb9dfbfc9629f339fc1574a1c52e6806/future-1.0.0-py3-none-any.whl
9f8e72085526aaa95383d219b6750b1fa45b865fd10d840cafa12ef78ab3bf27 85/be/bb14f9015d357c9dff395a065bd658d1f7a199eb1f8d3abb9f4792416f11/transnetv2_pytorch-1.0.5-py3-none-any.whl
"""

_VENDOR = """
919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737 87/62/9773de14fe6c45c23649e98b83231fffd7b9892b6cf863251dc2afa73643/einops-0.8.1-py3-none-any.whl
888981753e65cbaacfc07494370138b1700a27b1f0af587f4f9b47bc024161d0 d6/14/fc04d491527b774ec7479897f5861959209de1480e4c4cd32ed098ff8bea/timm-1.0.22-py3-none-any.whl
"""

_CUDA = """
fda147a344e8eaeca0c6ff113d2851ffca8f7dfc0a6c932374ee5c47caa649c8 a9/c1/dabe88f52c3e3760d861401bb994df08f672ec893b8f7592dc91626adcf3/cuda_bindings-12.9.4-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
54c5ae13b720864004609693c8db3f239e64ff16639a47a183ca85796e94605e 4f/1c/44888af10552b71c3b2cd810de38f11b4832f6625ebe5a18ad5bee77ea08/cuda_pathfinder-1.10.1-py3-none-any.whl
453611eb21a7c1f2c2156ed9f3a45b691deda0440ec550860290dc901af5b4c2 77/3c/aa88abe01f3be3d1f8f787d1d33dc83e76fec05945f9a28fbb41cfb99cd5/nvidia_cublas_cu12-12.9.1.4-py3-none-manylinux_2_27_x86_64.whl
096bcf334f13e1984ba36685ad4c1d6347db214de03dbb6eebb237b41d9d934f c1/2e/b84e32197e33f39907b455b83395a017e697c07a449a2b15fd07fc1c9981/nvidia_cuda_cupti_cu12-12.9.79-py3-none-manylinux_2_25_x86_64.whl
210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4 b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl
25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3 bc/46/a92db19b8309581092a3add7e6fceb4c301a3fd233969856a8cbf042cd3c/nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
949452be657fa16687d0930933f032835951ef0892b37d2d53824d1a84dc97a8 ba/51/e123d997aa098c61d029f76663dedbfb9bc8dcf8c60cbd6adbe42f76d049/nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl
c67884f2a7d276b4b80eb56a79322a95df592ae5e765cf1243693365ccab4e28 95/f4/61e6996dd20481ee834f57a8e9dca28b1869366a135e0d42e2aa8493bdd4/nvidia_cufft_cu12-11.4.1.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
9552e2231792e94b1ff17bc99e958cc0e6bbbaa4a9d91fa2dbeed97716628fe6 ad/28/b960e06d705a440c030edd84e16888ee14c743390bdb2a6368e92ffe8ef8/nvidia_cufile_cu12-1.14.1.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e 31/44/193a0e171750ca9f8320626e8a1f2381e4077a65e69e2fb9708bd479e34a/nvidia_curand_cu12-10.3.10.19-py3-none-manylinux_2_27_x86_64.whl
15da72d1340d29b5b3cf3fd100e3cd53421dde36002eda6ed93811af63c40d88 33/40/79b0c64d44d6c166c0964ec1d803d067f4a145cca23e23925fd351d0e642/nvidia_cusolver_cu12-11.7.5.82-py3-none-manylinux_2_27_x86_64.whl
73060ce019ac064a057267c585bf1fd5a353734151f87472ff02b2c5c9984e78 12/46/b0fd4b04f86577921feb97d8e2cf028afe04f614d17fb5013de9282c9216/nvidia_cusparse_cu12-12.5.10.65-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
f1bb701d6b930d5a7cea44c19ceb973311500847f81b634d802b7b539dc55623 56/79/12978b96bd44274fe38b5dde5cfb660b1d114f70a65ef962bcbbed99b549/nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl
ad730cf15cb5d25fe849c6e6ca9eb5b76db16a80f13f425ac68d8e2e55624457 6e/89/f7a07dc961b60645dbbf42e80f2bc85ade7feb9a491b11a1e973aa00071f/nvidia_nccl_cu12-2.27.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9 46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl
042f2500f24c021db8a06c5eec2539027d57460e1c1a762055a6554f72c369bd b5/09/6ea3ea725f82e1e76684f0708bbedd871fc96da89945adeba65c3835a64c/nvidia_nvshmem_cu12-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
fec150986817f2b4e7eed72ed059f2dcb9ba3856b9a96134e448eac946a6952f 86/ed/bb230dce7741f2778ba2ae3e8778fdb8bc58eee9fd95f07bf7b2d18e8081/nvidia_nvtx_cu12-12.9.79-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl
74caf5e34b66d9f3a429af689c1c7128daba1d8208df60e81106b115c00d6fca ab/a8/cdf8b3e4c98132f965f88c2313a4b493266832ad47fb52f23d14d4f86bb5/triton-3.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
"""

_SECCOMP = """
f30bb27d3d7d1c75363f6526a42d41a8cfca6aff572200f6107a8e292f295ce8 99/f9/9e62f6805eda6d777862e9699e309199dc45e98f2bfbe97cd294f5a449a2/mephi42_seccomp-2.5.6-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
"""

# Official download.pytorch.org/whl/{cpu,cu129}/{torch,torchvision}/ links.
_TORCH = {
    'cpu': ('cpu', 'ee40b8a4b4b2cf0670c6fd4f35a7ef23871af956fecb238fbf5da15a72650b1d',
            'c1be164e93c68b2dbf460fd58975377c892dbcf3358fb72941709c3857351bba'),
    'cuda': ('cu129', 'a3c703e74a88cccfeb4b1807c49d563a0a73793ba72d4fa035d4ac5885f3aefd',
             '5d741dff079cd9b9dfe690f2f14ba6db22bd9415838726ab795c378a12adbc3b'),
}
_SEC_MEMBER = 'seccomp.cpython-312-x86_64-linux-gnu.so'
_LOADER = Path(__file__).resolve().with_name('agent') / 'seccomp_loader.py'
_SEC_HASH = runpy.run_path(str(_LOADER))['SEC_SHA256']


def _name(record):
    return record.rsplit('/', 1)[-1]


def _pins(records):
    result = {}
    for record in records:
        name, version, _ = _name(record).split('-', 2)
        if name in result:
            raise ValueError(f'AI 依赖重复：{name}')
        result[name] = version
    return [f'{name}=={version}' for name, version in result.items()]


def _plan(mode):
    if boot._platform() != 'linux' or mode not in _TORCH:
        raise ValueError('本地 AI 需要 Linux/WSL x86-64 和已选定的 cpu 或 cuda 模式。')
    tag, torch, vision = _TORCH[mode]
    suffix = f'+{tag}-cp312-cp312-manylinux_2_28_x86_64.whl'
    base = {_name(line).split('-')[0]: line for line in (boot._COMMON + boot._LINUX).splitlines() if line}

    def reuse(names):
        return [base[name] for name in names.split()]

    shared = [f'{torch} {tag}/torch-2.10.0{suffix}', *_SHARED.strip().splitlines()]
    shared += reuse('filelock fsspec jinja2 markupsafe setuptools tqdm typing_extensions')
    if mode == 'cuda':
        shared += _CUDA.strip().splitlines()
    editor = shared + _TRANSNET.strip().splitlines() + reuse('pandas numpy pillow python_dateutil tzdata')
    worker = [*shared, f'{vision} {tag}/torchvision-0.25.0{suffix}', *_WORKER.strip().splitlines()]
    worker += reuse('annotated_doc annotated_types anyio av certifi click h11 hf_xet httpcore httpx idna '
                    'markdown_it_py mdurl packaging pydantic pydantic_core pygments pyyaml rich '
                    'shellingham typer typing_inspection')
    pins = set(_pins(worker))
    for line in Path(__file__).with_name('requirements-wemm.txt').read_text(encoding='utf-8').splitlines():
        pin = line.partition('#')[0].strip().replace('-', '_').lower()
        if pin and pin not in pins:
            raise ValueError(f'WeMM 清单与发行锁定版本不符：{pin}')
    return editor, worker, _VENDOR.strip().splitlines()


def _torch_wheel(folder, record, offline):
    digest, suffix = record.split()
    path = folder / _name(record)
    if os.path.lexists(path):
        boot._verify(path, digest)
    elif offline:
        raise FileNotFoundError(f'离线包缺少 {path}，未联网。')
    else:
        print(f'从 PyTorch 获取 {path.name}…', flush=True)
        for attempt in range(3):
            # HTTPS only. No redirects, pip configuration, proxy or credential discovery.
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_default_certs()
            conn = http.client.HTTPSConnection('download-r2.pytorch.org', timeout=120, context=context)
            try:
                with tempfile.NamedTemporaryFile(dir=folder, prefix='.torch-', delete_on_close=False) as out:
                    conn.request('GET', '/whl/' + quote(suffix))
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise OSError(f'PyTorch HTTP {response.status}')
                        shutil.copyfileobj(response, out, length=1 << 20)
                        if response.length:
                            raise OSError('PyTorch 文件下载不完整')
                    out.close()
                    boot._verify(Path(out.name), digest)
                    try:
                        os.link(out.name, path)
                    except FileExistsError:
                        boot._verify(path, digest)
                break
            except (OSError, http.client.HTTPException) as exc:
                if attempt == 2:
                    raise RuntimeError(f'下载 {path.name} 失败：{exc}') from exc
                time.sleep(attempt + 1)
            finally:
                conn.close()
    return path


# Test actual rule installation in a disposable child, never in the installer.
# Exit 2 means the system library is absent, not a broken library or filter.
_PROBE = r"""
import ctypes as c, errno, runpy, socket, sys
from pathlib import Path
loader = runpy.run_path(sys.argv[1])
library = sys.argv[2]
sec = loader['_system']() if library == 'libseccomp.so.2' else loader['_private'](Path(library))
if sec is None:
    sys.exit(2)
sec.seccomp_init.restype = c.c_void_p
ctx = c.c_void_p(sec.seccomp_init(0x7fff0000))
if not ctx:
    sys.exit(1)
try:
    for name in (b'socket', b'execve', b'execveat'):
        nr = sec.seccomp_syscall_resolve_name(name)
        if nr < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
            sys.exit(1)
    if sec.seccomp_load(ctx):
        sys.exit(1)
finally:
    sec.seccomp_release(ctx)
try:
    socket.socket().close()
except PermissionError as exc:
    sys.exit(0 if exc.errno == errno.EPERM else 1)
sys.exit(1)
"""


def _probe(python, env, library):
    return subprocess.run([python, '-ISB', '-c', _PROBE, _LOADER, library], env=env, timeout=15,
                          cwd=env.get('TMPDIR'), stderr=subprocess.DEVNULL).returncode


def _seccomp(python, env, wheel, *, private=None):
    result = _probe(python, env, 'libseccomp.so.2')
    if result == 0:
        return
    if result == 2:
        # The pinned CPython extension statically links libseccomp 2.5.6 and
        # exports its C API. No Python import, global loader changes or sudo.
        with zipfile.ZipFile(wheel) as archive:
            blob = archive.read(_SEC_MEMBER)
        if hashlib.sha256(blob).hexdigest() != _SEC_HASH:
            raise ValueError('私有 libseccomp 校验失败')
        if private is None:
            with tempfile.TemporaryDirectory(dir=env.get('TMPDIR')) as scratch:
                library = Path(scratch) / 'libseccomp.so.2'
                library.write_bytes(blob)
                result = _probe(python, env, library)
        else:
            library = boot._safe(private / 'libseccomp.so.2')
            with library.open('xb') as out:
                out.write(blob)
            boot._verify(library, _SEC_HASH)
            result = _probe(python, env, library)
        if result == 0:
            return
    raise RuntimeError('无法启用 seccomp 离线隔离，请检查 Linux 内核和 libseccomp.so.2。')


def _collect(mode, cache, offline, pip, env):
    groups = _plan(mode)
    boot._verify(boot._safe(pip), boot._PIP.split()[0])
    folder = boot._safe(cache / 'ai')
    if not offline:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    sec = boot._wheel(folder, _SECCOMP.strip(), offline)
    _seccomp(sys.executable, env, sec)

    def fetch(record):
        if record.split()[1].startswith(('cpu/', 'cu129/')):
            return _torch_wheel(folder, record, offline)
        return boot._wheel(folder, record, offline)

    # A single copy of torch and CUDA serves both isolated environments.
    records = dict.fromkeys(line for group in groups for line in group)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, records))
    return folder, sec, groups


def prepare(*, mode, cache, offline, pip, env) -> str:
    """Collect and verify the exact selected backend. Never downgrade explicit CUDA."""
    if mode == 'auto':
        mode = 'cuda' if boot._cuda(env) else 'cpu'
    _collect(mode, cache, offline, pip, env)
    return mode


_PIP_RUN = 'import sys, runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("pip",run_name="__main__")'
_CHECK = """
from importlib.metadata import distribution
from pathlib import Path
import sys
for pin in sys.argv[1:]:
    name, version = pin.split('==')
    dist = distribution(name)
    if dist.version != version or not Path(dist.locate_file('')).resolve().is_relative_to(Path(sys.prefix)):
        sys.exit('运行库版本或路径不符：' + pin)
"""


def _install(python, pip, env, folder, records, *, target=None):
    def run(*args):
        subprocess.run([python, '-IB', *args], env=env, cwd=env.get('TMPDIR'), check=True)

    args = ['-c', _PIP_RUN, pip, '--isolated', '--disable-pip-version-check', '--no-cache-dir',
            '--require-virtualenv']
    # Each direct file URI carries the release hash; no directory scanning,
    # remote dependency links, source distributions, or unverified extra wheels.
    files = [(folder / _name(r)).as_uri() + '#sha256=' + r.split()[0] for r in records]
    run(*args, 'install', '--no-index', '--no-deps', '--only-binary=:all:', '--require-hashes',
        '--no-compile', '--quiet', *(['--target', target] if target else []), *files)
    if not target:
        run(*args, 'check')
        run('-c', _CHECK, *_pins(records))


def _existing(runtime, fd):
    if 'vendor' in os.listdir(fd):
        with wm._directory(runtime / 'vendor') as current:
            if os.listdir(current):
                wm._vendor(runtime, Event())
                return True
    return False


def install(*, mode, cache, pip, env, editor, worker, runtime_root):
    """Offline only. Caller owns and rolls back the two newly created venvs."""
    runtime = boot._safe(runtime_root / 'viclip')
    with wm._directory(runtime, create=True) as fd:
        _existing(runtime, fd)  # Reject conflicting snapshots before touching either venv.
    # Also guard the private native-library write, before pip's own venv guard.
    for python in (editor, worker):
        if python.parent.name != 'bin' or not boot._safe(python.parents[1] / 'pyvenv.cfg').is_file():
            raise ValueError('AI 依赖只能安装到独立虚拟环境。')
    if editor.parents[1].samefile(worker.parents[1]):
        raise ValueError('智能镜头切与 WeMM 需要两个独立虚拟环境。')
    folder, sec, (transnet, wemm, vendor) = _collect(mode, cache, True, pip, env)
    _seccomp(worker, env, sec, private=worker.parents[1] / 'lib')
    _install(editor, pip, env, folder, transnet)
    _install(worker, pip, env, folder, wemm)
    with wm._directory(runtime) as fd:
        wm._lock(fd, True)
        if _existing(runtime, fd):
            return
        with tempfile.TemporaryDirectory(prefix='.viclip-', dir=runtime) as tmp:
            staged = Path(tmp) / 'vendor'
            _install(worker, pip, env, folder, vendor, target=staged)
            wm._vendor(Path(tmp), Event())
            os.rename(staged, 'vendor', dst_dir_fd=fd)
