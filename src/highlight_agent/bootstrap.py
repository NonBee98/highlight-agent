"""Hash-locked offline bundles and isolated AI environments. No work on import."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import errno
import hashlib
import http.client
import importlib.util
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote

from . import editor_wheels
from .media_tools import StartupError
from .paths import data_root, _wemm_at


# The installer may outlive the GUI. Only these events, never pip output,
# paths, URLs or exception text, are allowed back into the editor.
_STAGES = {
    'select': '正在检查 PyTorch 运行平台和可用设备…',
    'cpu': '正在准备并校验 PyTorch CPU 依赖包…',
    'apple': '正在准备并校验 Apple Silicon PyTorch 依赖包（CPU / MPS）…',
    'cuda': '正在准备并校验 PyTorch CUDA 依赖包…',
    'conda': '正在安装 Intel Mac 预编译 PyTorch CPU 环境…',
    'install': '正在安装独立 PyTorch 运行库和推理依赖…',
    'verify': '正在独立进程中验证 PyTorch 和推理依赖…',
}
_REPAIR = '请关闭编辑器，在安装编辑器的 Python 环境中运行 python -m highlight_agent.bootstrap --repair，再重启编辑器'
_USE_PIP = '请激活新虚拟环境，在源码目录运行 python -m pip install --only-binary=:all: .，然后运行 highlight-agent'
_AI_PYTHON = ('独立 AI 运行库锁定 CPython 3.12。请在单独的 3.12 环境中从同一份源码运行 '
              'python -m pip install --only-binary=:all: .，再运行 python -m highlight_agent.bootstrap --auto')
_ERRORS = {
    'python': '请使用 64 位 CPython 3.12 或更高版本',
    'editor-abi': '当前 Python ABI 暂无编辑器安装锁。' + _USE_PIP,
    'glibc': 'CPython 3.15 锁定的 orjson 需要 glibc 2.39 或更高版本。' + _USE_PIP,
    'worker-abi': _AI_PYTHON,
    'space': '磁盘空间不足', 'access': '目录权限不足或文件被占用',
    'exists': '安装目录或文件已存在，未覆盖', 'network': '无法下载依赖包，请检查网络',
    'busy': '另一进程正在安装 PyTorch，请等待完成后再试',
    'external': '便携版或已指定外置解释器，未修改运行库',
    'existing': '已有 PyTorch 环境缺少校验标记，未使用或覆盖。' + _REPAIR,
    'legacy': '检测到旧版 PyTorch 环境，原目录将保留。' + _REPAIR,
    'incomplete': '独立 PyTorch 环境未完成安装或校验未通过，已保留原目录。' + _REPAIR,
    'conflict': '已有运行库与指定版本不符，未覆盖。请改用 --auto',
    'cache': '缺少本地依赖文件', 'verify': '依赖完整性校验未通过或目录不安全',
    'subprocess': '独立环境安装或依赖检查未通过', 'other': '请检查网络、磁盘空间和目录权限',
}
_events = None


def _send(key):
    try:
        os.write(_events, (key + '\n').encode('ascii'))
    except OSError:  # A closed GUI must not interrupt pip or rollback.
        pass


def _stage(key):
    if _events is None:
        print(_STAGES[key], flush=True)
    else:
        _send(key)


def offline_requested():
    return any(os.getenv(key) == '1' for key in ('HIGHLIGHT_OFFLINE', 'HF_HUB_OFFLINE'))


class InstallError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(error_message(reason))


def error_message(reason):
    message = _ERRORS[reason]
    if reason in ('existing', 'legacy', 'incomplete') and needs_worker_python():
        return message.replace(_REPAIR, _AI_PYTHON.replace('--auto', '--repair'))
    return message


def _reason(exc):
    if isinstance(exc, InstallError):
        return exc.reason
    cause = exc.__cause__ or exc
    if isinstance(cause, OSError) and cause.errno == errno.ENOSPC:
        return 'space'
    if isinstance(cause, PermissionError):
        return 'access'
    if isinstance(cause, FileExistsError):
        return 'exists'
    if isinstance(cause, FileNotFoundError):
        return 'cache'
    if isinstance(cause, (ConnectionError, TimeoutError, ssl.SSLError, http.client.HTTPException)) or (
            isinstance(exc, RuntimeError) and isinstance(cause, OSError)):
        return 'network'
    if isinstance(cause, ValueError):
        return 'verify'
    if isinstance(cause, subprocess.SubprocessError):
        return 'subprocess'
    return 'other'


def safe_error(exc):
    reason = _reason(exc)
    if reason == 'worker-abi':
        return error_message(reason) + '。'
    return 'PyTorch 运行库安装失败：' + error_message(reason) + '。请在「设置 → 通用 → 本地模型」重试。'


# Release lock: SHA-256 and files.pythonhosted.org/packages/ paths from PyPI.
# requirements.txt remains the source for the project's wheel metadata. These
# are its resolved binary dependencies, including pip and the build backend.
# Only these exact files are opened, never a wildcard or an untrusted index.
_PIP = """
5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb 81/58/267b69da183283de67d6f1567dca30b7725f556a5a96451a096e426097e4/pip-26.3.1-py3-none-any.whl
"""

_COMMON = """
6bc31bbbec6dfaaedc1676dbc11dbda96fe22a2b5c400e9ebad113fec44a9dc6 5e/b1/9530d6bee606979d54501adcc767d958a38929827f11a524b0d93429d2ad/annotated_doc-0.0.7-py3-none-any.whl
f072f4d804ea359e4eaf198b1af7a8b0943881a87f31bb764f8bf219bb9419e0 99/91/8acff4f5e50511b911bbccb72b8628a49c68ce14148cd9f6431094859a90/annotated_types-0.8.0-py3-none-any.whl
c66ae634e0b8228396b801741beb3294326d4b6102f7bba4041c0dfb58c29026 a9/16/7757fb84c819accc7d7e9af5291b261e4abb8627ee040f99e7d35ef2457a/anyio-4.16.0-py3-none-any.whl
7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f 6d/39/5eec3296860b94ac20bb8ed807725b88f6adfab3f343df592afd975f5f86/certifi-2026.11.20-py3-none-any.whl
8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37 31/7d/164b7ffc8624fe9efb4221bf9af485d5c1e41b9ae118045d2b6dc5457d8b/click-8.5.1-py3-none-any.whl
896f48462042bb4f162147eb8fac7e858753dc1f486765709baf105d70e4fc5b c4/c1/3b74c030262a1b38b1fee180f80b4007bbc11c9ac12028cb18c7bcecaec9/fastapi-0.165.0-py3-none-any.whl
115d34506566898db8d5ff1e2a09a7a5714442ba3e85c9865bd8fa77d7ce3a05 61/fe/ff61ca3deea39427f160258a1ab5219db9058893e3eca33f62c881d43614/filelock-4.6.2-py3-none-any.whl
8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f 6c/c0/a98505f18594f1bce828bb159cec0fcf9860562f1a2c85913409fc8f3d9e/fsspec-2026.9.0-py3-none-any.whl
0d5170c3dfa445ee932979ecf0abac43a3814b603868d4d2c6efec5b5605372c fd/a1/b9fd9e9ca76ebb88ae503a2383661bbb3a37db87f51a457fcc6090e3d974/gradio-6.32.0-py3-none-any.whl
12c9d2d940df28eb8dce58eef61f5e808265ad87bbbca53704d1330aa701e5e2 b5/56/ce1104ac287709af37628c4bd3b24f0e78c925facda3dc8915d10b787846/gradio_client-2.7.2-py3-none-any.whl
7f7975bab18c729a257a8b1ae9dcd70b7cafb1720481beae47719af57c35fa64 28/27/3d6dcadc8a3214d8522c1e7f6a19554e33659be44546d44a2f7572ac7d2a/groovy-0.1.2-py3-none-any.whl
63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86 04/4b/29cac41a4d98d144bf5f6d33995617b185d14b22401f75ca86f384e87ff1/h11-0.16.0-py3-none-any.whl
76b8cb8be6abe62d74c1ad2d35b42f0629db89aa9e1a8d033cecfe7c856eeab3 30/2d/afff2ee87e75d8eb85c92bb8cf0e15b05c23c2ebd8fd8dec781d8601ed7f/hf_gradio-0.4.1-py3-none-any.whl
2d400746a40668fc9dec9810239072b40b4484b640a8c38fd654a024c7a1bf55 7e/f5/f66802a942d491edb555dd61e3a9961140fd64c90bce1eafd741609d334d/httpcore-1.0.9-py3-none-any.whl
7efa2a2bb6ee1c499859276252e65083b7ac434f9781a96c9a6d7178b9eec252 3a/99/f09b0debe5548a1c72bda118309d664b281d463670d7afc54094e21784ab/httpcore2-2.18.1-py3-none-any.whl
6734dcf742ced6e8018e45d3f9f7728975b6b3e1085a24f3e2c056069d858bd1 82/c6/dddba524648da23345e446e6413530474e19e44122dba752d34ae7c4ae57/httpx-0.29.0-py3-none-any.whl
72412b3d2491b60287ed0d261b197e3b1b884212a2054925cc486a8f3d878372 ec/bc/be583006efe6a5bd50d64d3bbbea90d2bd42a5541868eda4d13359e17d18/httpx2-2.18.1-py3-none-any.whl
e70940e7dda7b2c49d5bfe521d380501322ba9b96c33745318ffd902793c5ad6 3f/46/7eaf352186f0255785a32016ea418f1f8a835b660a91c2cf14af70474ed5/huggingface_hub-2.8.0-py3-none-any.whl
31a31af1332d71003834bba75d6ace36b5c68932a27e803d745d3fb0e78988e4 30/a7/caf58945e4b58d65a2e1600a58874c054186ed409c4ea39de423a0862dcb/idna-3.22-py3-none-any.whl
85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67 62/a1/3d680cbfd5f4b8f15abc1d571870c5fc3e594bb582bc3b64ea099db13e56/jinja2-3.1.6-py3-none-any.whl
54aabf22be5c222fb6267aa11bed4c616658c7cee1ba0dc9bd87a1e3258395ad 18/9e/fe8e0e95757f448e97099819bdfcd0efeea28b85abb4944c13fa9165fe16/markdown_it_py-4.4.0-py3-none-any.whl
84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8 b3/38/89ba8ad64ae25be8de66a6d463314cf1eb366222074cfda9ee839c56a4b4/mdurl-0.1.2-py3-none-any.whl
4a89e02f1076c46b95c8e8c7ab86626b9c4f4ab4fa326943c49d1f764947ada1 a8/11/2a454666d336b0e35f58e552aa45edc03a6f9e18012465b9e39aa0314418/openai-3.61.0-py3-none-any.whl
fabde235081afc2c5a5203d5df75e15297720295c423a6258ac729b60d6ac15e df/7a/5fb1f2575720f2eede57a24fa0b30a44b12e38d3ca1ca1268a4df2b6475b/opentelemetry_api-1.46.2-py3-none-any.whl
81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2 ba/7b/5504f91c9c2733f693d7759e50ede5d27119d4da7e5836c46d3b5ff81d56/packaging-26.4-py3-none-any.whl
98f0f24e85721ea6f4a4998df158600f96a77093d4448b0d4b445eb874a8b2e5 3b/f9/c4b061f08fac83490764f01e02114b7fa74e6b0ba0f9d0cf6eccf6efad7d/portable_ffmpeg-0.5.0-py3-none-any.whl
653a2ad9f6d8858529c77c72717d0ea991d6c6837fe683246b2f4b2bbfc3fadc 8a/8c/824a686c4ba815ddb0722f9e66272088bccd4e1ae1d2f7015375e4a4fc7f/pydantic-2.14.4-py3-none-any.whl
65617e33033874b59d87db603aa1ed450633288aefead953b30bded59cb599a6 a6/53/d78dc063216e62fc55f6b2eebb447f6a4b0a59f55c8406376f76bf959b08/pydub-0.25.1-py2.py3-none-any.whl
2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9 71/46/17f022dd3e953bf20a04a028a21ec746d942f8d2af30fa0f124fa0e6a684/pygments-2.21.0-py3-none-any.whl
a5e246f79eb80475e691bf93862cead98decd8a498cf53ba0516fcdc0f50dc1c 2f/a9/52b89563d154433d79b51ed1eb4842bf7334cb2696891a7fe135618853d7/python_dateutil-4.0.0-py3-none-any.whl
e6d7a974551954caacf5ac128d33f7908a36c75e703eeb532a2a65184ed17e80 e3/a2/d2348b0d28c7aa56c453e2d0d2594f2e6e2628c255ea15b5ff36e4ba712f/python_multipart-0.0.36-py3-none-any.whl
7fed3fee8fd6bd4a2b7b75a8d56021d0624127bf69bd5691f115db929ac570b3 b6/25/564f3fc5b70c1398d706c51f2b1470d0ea0b1b2f96fee67877b6f5bdf3b6/pytz-2026.6-py2.py3-none-any.whl
33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb 82/3b/64d4899d73f91ba49a8c18a8ff3f0ea8f1c1d75481760df8c68ef5235bf5/rich-15.0.0-py3-none-any.whl
5332ca32a4dcfd816ef4ec7934b5664dcbaebc11ba154108f24466a9cda6ac2b 75/e0/19114dbad8b59470458fe964b88bb7c03fd3895048390e4eef1d4c4cab56/safehttpx-0.1.9-py3-none-any.whl
de78a3b8e0feda74cabc54aab2da702113e33ac9d9eb9d2389bcf1f58b7d9177 6a/23/8146aad7d88f4fcb3a6218f41a60f6c2d4e3a72de72da1825dc7c8f7877c/semantic_version-2.10.0-py2.py3-none-any.whl
ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2 ef/55/6dc6d6bb953bdfc52519a0059592c52b6e3b8ad51cf8256dffceb55b0610/setuptools-84.2.1-py3-none-any.whl
7ecfff8f2fd72616f7481040475a65b2bf8af90a56c89140852d1120324e8686 e0/f9/0595336914c5619e5f28a1fb793285925a8cd4b432c9da0a987836c7f822/shellingham-1.5.4-py2.py3-none-any.whl
2f6da418d1f1e0fddd844478f41680e794e6051915791a034ff65e5f100525a2 e9/44/75a9c9421471a6c4805dbf2356f7c181a29c1879239abab1ea2cc8f38b40/sniffio-1.3.1-py3-none-any.whl
478c0ab3b4ced6e82719849c118fa406f0278a3499c1a898cd15cd31bdc38ce4 88/2e/947cfe02def9371c07cd5bf5b6b61c829e9aecb9904db02a66cfafbc1eec/starlette-1.10.0-py3-none-any.whl
592064ed85b40fa213469f81ac584f67a4f2992509a7c3ea2d632208623a3680 b5/11/87d6d29fb5d237229d67973a6c9e06e048f01cf4994dee194ab0ea841814/tomlkit-0.14.0-py3-none-any.whl
5420da0446299e28e4ffacbf567e78f76c304202c830ce2d8333284137ec592e 62/3b/1be88874b4a3ba59026e1eb28bf3a1e9b56641162e86cbfd38baeb3282d9/tqdm-4.70.2-py3-none-any.whl
9aaaedaefaf06d8b206278cf8b5012bc897f485a874503501e12d776df78951c 51/e9/3a7820be2bb0fe53b6bc9c3be26d3d1158004e4c3ab953aa6840b955b1e9/truststore-0.10.5-py3-none-any.whl
263ada9e3ccb6a12d5d40daaf0d1e7410d8fc34d1db6866fe75b3aecccb5e2de a9/07/02fb328b19ad9994ab8cbfa34b99d8e3620c545bdafe6176a123bdc3998b/typer-0.29.4-py3-none-any.whl
481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8 49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80/typing_extensions-4.16.0-py3-none-any.whl
bc210535442b39e1bf2805e0c7a17dfd6a4ace760c84c7f7d16245d23a6b1c39 de/0c/ea2544850a7c135e15033a5c7a8e7211136184b7ae63e2239d557c2b3019/typing_inspection-0.4.5-py3-none-any.whl
0a10eec6e13ef16b627fabed9a5f2ba61a62b1c67f327305f4e7e412a70b4aec 0a/66/9a06c2227fedfd4919f0eaaa8b94377d9730882a7e4f95823c9a331ab5e1/tzdata-2026.6-py2.py3-none-any.whl
bee604c5af6e15fb0584913c632b222c09db1048c26fc05053203207c4b9e37d d2/05/3f8e143f2180eb21ed5e28b3c319143960c797c68852744c4d9116480928/uvicorn-0.55.0-py3-none-any.whl
3217dcc807155e45db462d7ef2431f5ddda0d7273b700d05a67b271ceb1287ab 2e/29/69cfbb602cd91690c55d38ba9fe53e6a7e76a6fa647bf38f19c138d25449/wheel-0.48.0-py3-none-any.whl
"""

_LINUX = """
11b038fd6a842030fb7d2bc9bb43c1fe3fe57009f98fe7c9ac9a5c26e1c4c190 ce/11/93c598ed5b6add25853444c65f0a7a74186d4f919d272ec20f27f28a9af4/av-19.1.0-cp312-abi3-manylinux_2_28_x86_64.whl
4b9dd0173ca5e01d1eb307d3c184fe8c09bdc168ede560889b1018d216d38c61 b6/cc/b0b5b6b1ff4544bec3a702d5ad2e0badf22db296d16277a6ee59dabaffdc/brotli-1.2.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
37ca99065226ae1795d51108603d3b7822e2f95b6e643aa10a10ab59d0704802 5c/10/512cf2d89ed1c9bd559ad6d7c44ef79f956d0ef44cb3817977244c201332/hf_xet-1.8.2-cp38-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
3fcc29e0ed1e29888b5309ff1e36fa93214b3192dd6cc618bdc345057f198b85 3d/c8/0ba82c5042dfdf1188819646dacfd8303adc17aab056076329727fba6422/jiter-0.21.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
8e124f974786f831d6043728e38296969d3579db8896fe004682f5758e613581 4f/a7/aeedb5140afa41fc74c225e9184ab96723a6e873b6ee1c9fede7283456d8/markupsafe-3.0.4-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507 99/61/522b973ba38987b22a4a71beaed2ea6ac9fd4f687baaa2bc9a45100625e0/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
7d387d4a64abe0c737440d38b5a90822f9bbcc10c8ce06a35904d6ecf7a2fb30 c2/be/cdf44e32b580af6c0e8f237665c538e6a5a37872f865e92e08fb854d5fd9/opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl
bceadfd314bd238f584fc229a4bbaf0e573597e7a026dec5429fbf29fd66c641 ea/8c/bb07c368abbf4021c4cd01c12edb526e00090f7f750ff1b88da6e6b6c7a6/orjson-3.13.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
fd9db4e343bdea7949c1daa8c532839ebf3ab00176b435b51cd8528af1e3d045 b3/23/bbcf4ce35c6d19c4b124a988bb7826ce524725468c714e2c25509809cecc/pandas-3.1.2-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
42d63be3af4f9b951b199b0a9d23365d37ab14687e6d77b74940432c8515c4ca e6/99/fdf65cc539e266ab93546c261bdf98411fe165c6e4e13f9dbf597097192b/pillow-13.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
8c5372652d49153687dd3276d8750527cf10dc5088c17122ab755db96c1c728a 83/a6/791a4c00de84ecfe09c1361894d766750948c098551535c70c430ed7f188/portable_ffmpeg_full-0.5.0-py3-none-manylinux_2_28_x86_64.whl
470bbc2495367f60d3ca849a8039e4c164701d10637e7743f4427d92651bdb6d be/5b/897bf2e3cc5f65dc01507d90323c13cab659c0432cc3c70b353e5be40f2f/pydantic_core-2.50.5-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
16aa9de7f6e3f71936a4bd131b00fe968a35c5964ae7a2af6395c69686860426 04/ab/fceba584a2f90d2a598200c932c94f1c2ce6f01290a0b0a4971097e46004/pyyaml-6.0.5-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl
"""

_MAC = """
e4fb20a760c25339253716d4b5e726bbd5a6d0738116a97cc944378f42086940 da/04/63c5a86045eab856c882a8875e7c195343049887de6e85c4cc7d91043bac/av-19.1.0-cp312-abi3-macosx_11_0_x86_64.whl
de499e2492c8106a5e163d3cf5b6726e2797f9234cfbc6055fbb5f9d8f198f39 98/c3/59d6445882214a47eab34e763aacc8dce18c4e7f9c5e2d9c95df9a7f7a3d/brotli-1.2.1-cp312-cp312-macosx_10_13_x86_64.whl
76fc28c461ccefc2cdb6903d708699fd04ab77476820acf4100f7f9665a73501 0b/0c/15a7d57b27fb6167acd9af14808384b613882dc3e9ee7dd5ff3682648970/hf_xet-1.8.2-cp38-abi3-macosx_10_12_x86_64.whl
fab2216d63dc6f13ba92360bae73cbcdc4d2fc2a4cdd54cf966d1776950c3b91 01/fd/30cb61b5879805df31183dddc1065665fd9ebffc5bb0e1db10491214b8fe/jiter-0.21.0-cp312-cp312-macosx_10_12_x86_64.whl
61631e08084be9e21a8967ec3139c7616ed7c5e9368e05c86d1b39562c8a57b6 81/09/4c59d56b8461ae8eb0d8ba34bb25b7e618547044679d58a82ef9b2479fc1/markupsafe-3.0.4-cp312-cp312-macosx_10_13_x86_64.whl
41c5a21f4a04fa86436124d388f6ed60a9343a6f767fced1a8a71c3fbca038ff 82/5d/c00588b6cf18e1da539b45d3598d3557084990dcc4331960c15ee776ee41/numpy-2.2.6-cp312-cp312-macosx_10_13_x86_64.whl
365bb2e486b50feffc2d07a405b953a8f3e8eaa63865bc650034e5c71e7a5154 05/14/7e162714beed1cd5e7b5eb66fcbcba2f065c51b1d9da2463024c84d2f7c0/opencv_python_headless-4.12.0.88-cp37-abi3-macosx_13_0_x86_64.whl
fb8644dc6d705e1269ed2842bf4dbe2b4e50d670de503bf79d5cef3a5148a4c7 98/17/ed65f84ed5ed6a1e06eb628611b4172e7480fc4ad92594856751a6363cac/orjson-3.13.0-cp312-cp312-macosx_10_15_x86_64.macosx_11_0_arm64.macosx_10_15_universal2.whl
591afc1752e934df6ed12b87df3f5901dff47933df90be4b605617e031f6eff4 87/36/68075a97bc4513e73914b4189999c85aa6dec9af4872068e2e5d15db6f66/pandas-3.1.2-cp312-cp312-macosx_10_13_x86_64.whl
67c8d44ad89fa7eb88de5d6ef6199b1e03dd24974f85a67639fc8badb801fe79 7a/b8/58d79332229482eb0d27c82973850808c19d37e5bdc14443d3417bd373f5/pillow-13.0.0-cp312-cp312-macosx_10_13_x86_64.whl
ee690f9165fe20e7ddea36c0c7f7697494c8f62d36419f7eaf3a6243b07d9485 02/92/c30de4e25eb917575ba85adbe3ca2245d5813a76d93156b8f68046668724/portable_ffmpeg_full-0.5.0-py3-none-macosx_12_0_x86_64.whl
24d23de96195ff9637e5940a7fbde3bea6a355b26fb5f491737dd803aa5d5a93 2e/ce/c79f87db419571137da902afa5cb16f7a981943bb9e0a520886fc4ed06e6/pydantic_core-2.50.5-cp312-cp312-macosx_10_12_x86_64.whl
0fffddba0026fe4ef2b98b7a6f0066e70b83dff1cf0fb51749d779c139cf6872 ce/95/99ed2e118f4082357a8d1fba4f305a03f39311a7983241a318aa6043f7dc/pyyaml-6.0.5-cp312-cp312-macosx_10_15_x86_64.whl
"""


def _apple_silicon():
    return sys.platform == 'darwin' and platform.machine().lower() == 'arm64'


def _mac_bundle():
    return 'wemm-osx-arm64' if _apple_silicon() else 'wemm-osx-64'


def runtime_label(mode):
    # 'cpu' means non-CUDA here. Only the inference worker can verify MPS.
    if _apple_silicon() and mode in (None, 'cpu'):
        return 'Apple Silicon（CPU，MPS 由任务运行时检测）'
    return mode.upper() if mode else ''


def needs_worker_python():
    # Only Intel Mac gets its own interpreter in a verified conda prefix.
    return (sys.platform in ('linux', 'win32') or _apple_silicon()) and sys.version_info[:2] != (3, 12)


def _require_worker_python():
    if needs_worker_python():
        raise InstallError('worker-abi')


def _platform(*, editor=False):
    if sys.implementation.name != 'cpython' or sys.version_info[:2] < (3, 12):
        raise InstallError('python')
    if (sys.platform not in ('linux', 'darwin') or sys.maxsize < 2**32
            or (sys.platform == 'linux' and platform.machine().lower() != 'x86_64')):
        raise RuntimeError('需要 Linux/WSL x86-64、Intel macOS 13+ 或 Apple Silicon macOS 15+。')
    if sys.platform == 'darwin':
        from .media_tools import media_platform, StartupError
        try:
            media_platform()
        except StartupError as exc:
            raise RuntimeError(str(exc)) from exc
    if not editor:  # ai_bundle._plan also enters here directly.
        _require_worker_python()
    return sys.platform


def _editor_minor():
    import sysconfig
    if sys.version_info[0] != 3 or sysconfig.get_config_var('Py_GIL_DISABLED'):
        raise InstallError('editor-abi')
    return sys.version_info[1]


def _editor_records(system):
    if system not in ('darwin', 'linux'):
        raise InstallError('verify')
    minor = _editor_minor()
    try:
        lock = editor_wheels.select(_MAC if system == 'darwin' else _LINUX, minor)
    except ValueError as exc:
        raise InstallError('editor-abi') from exc
    if system == sys.platform == 'linux' and minor == 15 and hasattr(os, 'confstr'):
        try:
            libc = os.confstr('CS_GNU_LIBC_VERSION')
        except (ValueError, OSError):
            libc = None
        version = re.fullmatch(r'glibc (\d+)\.(\d+)(?:\.\d+)?', libc or '')
        if not version or tuple(map(int, version.groups())) < (2, 39):
            raise InstallError('glibc')
    return [line for line in (_COMMON + lock).splitlines() if line]


def _safe(path):
    if (path.anchor != '/' or path == Path('/') or '..' in path.parts
            or any(c in str(path) for c in ':\r\n')
            or any(p.is_symlink() for p in (*reversed(path.parents), path))):
        raise ValueError(f'请使用不含软链接、..、换行和冒号的绝对路径：{path}')
    return path


def _require_new(path):
    if os.path.lexists(path):
        raise FileExistsError(f'{path} 已存在，不覆盖或混装。请先备份并移开，或换用新的安装目录。')


# Fixed final paths: a crash can strand a whole venv before the receipt is linked.
_REPAIR_SLOTS = ('.ai-repair', '.ai-repair-1', '.ai-repair-2', '.ai-repair-3')


def _outside_workers(home, *paths):
    if any(p.is_relative_to(home / d) for p in paths
           for d in ('.venv-wemm', '.venv-transnet', '.ai-cuda', '.ai-cuda-ready',
                     *_REPAIR_SLOTS, '.ai-repair-ready')):
        raise ValueError('数据和离线包不能位于独立环境内。')


def _env(tmp, offline):
    # Empty temporary HOME keeps pip, urllib and the backend away from user
    # settings, netrc, keyrings, proxies, caches and alternative package feeds.
    env = dict(PATH=os.defpath, HOME=str(tmp), TMPDIR=str(tmp), LANG='C.UTF-8',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT='1', PIP_NO_CACHE_DIR='1',
               PIP_KEYRING_PROVIDER='disabled', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PIP_ONLY_BINARY=':all:', GRADIO_ANALYTICS_ENABLED='False',
               HF_HUB_OFFLINE='1', CUDA_CACHE_DISABLE='1', OPENBLAS_NUM_THREADS='1')
    if offline:
        env['PIP_NO_INDEX'] = '1'
    for key in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER'):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _verify(path, digest):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or
            getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f'依赖不是常规文件：{path}')
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
            raise ValueError(f'SHA256 校验失败，未覆盖：{path}。请移走损坏文件再联网重试。')


def _download(suffix, target):
    # HTTPSConnection does not follow redirects, consult .netrc or use proxies.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if sys.platform in ('darwin', 'win32'):
        try:
            import certifi
        except ImportError:  # optional source installer without editor dependencies
            context.load_default_certs()
        else:
            context.load_verify_locations(cafile=certifi.where())
    else:
        context.load_default_certs()
    # Only release-lock records can select these origins, never user input.
    host, base = 'files.pythonhosted.org', '/packages/'
    if suffix.startswith(('cpu/', 'cu128/')):
        host, base = 'download-r2.pytorch.org', '/whl/'
    elif suffix.startswith(('osx-64/', 'noarch/')):
        host, base = 'conda.anaconda.org', '/conda-forge/'
    conn = http.client.HTTPSConnection(host, timeout=90, context=context)
    try:
        conn.request('GET', base + quote(suffix))
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError(f'{host} HTTP {response.status}：{target.name}')
            shutil.copyfileobj(response, target, length=1024 * 1024)
            if response.length:
                raise OSError(f'{host} 下载不完整')
    finally:
        conn.close()


def _wheel(directory, record, offline):
    digest, suffix = record.split()
    path = directory / suffix.rsplit('/', 1)[-1]
    if os.path.lexists(path):
        _verify(path, digest)
        return path
    if offline:
        raise FileNotFoundError(f'离线包缺少 {path}，未联网。')
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix='.download-',
                                             delete_on_close=False) as tmp:
                _download(suffix, tmp)
                tmp.close()
                _verify(Path(tmp.name), digest)
                try:
                    os.link(tmp.name, path)  # atomic, no replacement
                except FileExistsError:
                    _verify(path, digest)
            return path
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f'下载 {path.name} 失败：{exc}') from exc
            time.sleep(attempt + 1)


def _wheels(cache, system, offline, *, editor):
    records = _editor_records(system) if editor else []
    directory = _safe(cache / 'editor')
    if not offline:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    pip = _wheel(directory, _PIP.strip(), offline)
    if not editor:
        return pip, []
    print('正在校验编辑器及构建工具依赖…' if offline else '正在准备并校验编辑器及构建工具依赖…', flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        wheels = list(pool.map(lambda line: _wheel(directory, line, offline), records))
    return pip, wheels


def _run(python, env, *args, cwd=None):
    subprocess.run([python, '-IB', *args], env=env, cwd=cwd or env['TMPDIR'], check=True)


def _minimal_venv(path):
    # PEP 405 for distributions that split the venv and ensurepip modules out
    # of the standard library. Never copy site-packages or an activated venv.
    base = Path(sys._base_executable).resolve(strict=True)
    (path / 'pyvenv.cfg').write_text(
        f'home = {base.parent}\ninclude-system-site-packages = false\n'
        f'version = {platform.python_version()}\nexecutable = {base}\n', encoding='utf-8')
    (path / 'bin').mkdir()
    interpreter = f'python{sys.version_info[0]}.{sys.version_info[1]}'
    (path / 'lib' / interpreter / 'site-packages').mkdir(parents=True)
    for name in ('python', 'python3', interpreter):
        (path / 'bin' / name).symlink_to(base)


@contextmanager
def _venv(path, env, *, installing=False):
    # Console scripts contain absolute paths. Create in place and only roll
    # back the newly owned inode if an exception/interrupt leaves it unfinished.
    _require_new(_safe(path))
    path.mkdir(mode=0o700)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if installing:
            (path / '.installing').touch(exist_ok=False)
        if importlib.util.find_spec('venv') is None:
            _minimal_venv(path)
        else:
            _run(sys.executable, env, '-m', 'venv', '--without-pip', path)
        python = path / 'bin/python'
        _run(python, env, '-c',
             'import sys, os, sysconfig; from pathlib import Path; '
             f'sys.exit(sys.version_info[:2] != {sys.version_info[:2]!r} or sys.prefix == sys.base_prefix '
             'or not os.path.samefile(sys.prefix, sys.argv[1]) '
             'or not Path(sysconfig.get_path("purelib")).resolve().is_relative_to(Path(sys.argv[1])))', path)
        yield python
    except BaseException:
        if os.path.lexists(path) and os.path.samestat(path.lstat(), os.fstat(fd)):
            shutil.rmtree(path)
        raise
    finally:
        os.close(fd)


def _install_wheels(python, env, pip, wheels):
    # Execute pip from the hash-pinned wheel, not from the parent interpreter.
    _run(python, env, '-c',
         'import sys, runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("pip",run_name="__main__")',
         pip, '--require-virtualenv', 'install', '--no-index', '--no-deps',
         '--only-binary=:all:', '--no-compile', '--quiet', *wheels)


def _install_editor(source, python, env, pip, wheels):
    # Recheck against the release lock at install time, even if another
    # process changed the cache while we were preparing AI dependencies.
    pins = {line.rsplit('/', 1)[1]: line.split()[0]
            for line in [_PIP.strip(), *_editor_records(sys.platform)]}
    if [p.name for p in (pip, *wheels)] != list(pins):
        raise InstallError('verify')
    _verify(pip, pins[pip.name])
    files = [p.as_uri() + '#sha256=' + pins[p.name] for p in (pip, *wheels)]
    _install_wheels(python, env, pip, ['--require-hashes', *files])
    # Build a pure Python wheel from a narrow source copy. setuptools may
    # write build/ and *.egg-info; don't touch the user's source or settings.
    build = Path(env['TMPDIR']) / 'source'
    build.mkdir()
    for pattern in ('pyproject.toml', 'requirements.txt', 'README.md', 'THIRD_PARTY_NOTICES.txt',
                    'src/highlight_agent/*.py', 'src/highlight_agent/agent/*.py',
                    'src/highlight_agent/assets/icons/*.svg', 'src/highlight_agent/assets/mobile_graph.bin',
                    'src/highlight_agent/requirements*.txt', 'requirements-wemm.txt'):
        for src in source.glob(pattern):
            dest = build / src.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_safe(src), dest)
    _run(python, env, '-m', 'pip', '--require-virtualenv', 'wheel', '--no-index',
         '--no-build-isolation', '--no-deps', '--quiet', '--wheel-dir', 'dist', '.', cwd=build)
    wheel, = (build / 'dist').glob('highlight_agent-*.whl')
    _install_wheels(python, env, pip, [wheel])
    _run(python, env, '-m', 'pip', 'check')
    _run(python, env, '-c', 'import highlight_agent,sys; from pathlib import Path; '
         'sys.exit(not Path(highlight_agent.__file__).is_relative_to(sys.prefix))')


def _defaults(python, home, runtime_root, *, worker=False):
    # ASCII only: .pth files on CPython 3.12 are read in the locale encoding.
    interpreter = 'python3.12' if worker else f'python{sys.version_info[0]}.{sys.version_info[1]}'
    site = python.parents[1] / 'lib' / interpreter / 'site-packages'
    with (site / 'highlight_roots.pth').open('x', encoding='ascii') as out:
        for key, path in [('HIGHLIGHT_HOME', home), ('HIGHLIGHT_RUNTIME_ROOT', runtime_root)]:
            if (key == 'HIGHLIGHT_RUNTIME_ROOT' and 'HIGHLIGHT_WEMM_PYTHON' in os.environ
                    and key not in os.environ):
                continue
            print(f'import os; os.environ.setdefault({key!r}, {ascii(str(path))})', file=out)


def _cuda(env):
    if env.get('CUDA_VISIBLE_DEVICES') in ('', '-1'):
        return False
    # Driver metadata only. Bound slow/unresponsive drivers in a child.
    probe = '''
import ctypes as c, sys
from pathlib import Path
wsl = Path('/usr/lib/wsl/lib/libcuda.so.1')
if sys.platform == 'win32':
    drv = c.WinDLL('nvcuda.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
else:
    drv = c.CDLL(str(wsl) if wsl.is_file() else 'libcuda.so.1')
version, count, dev, major = (c.c_int() for _ in range(4))
if (drv.cuInit(0) or drv.cuDriverGetVersion(c.byref(version)) or version.value < (12080 if sys.platform == 'win32' else 12090)
        or drv.cuDeviceGetCount(c.byref(count))):
    sys.exit(1)
for i in range(count.value):
    if (not drv.cuDeviceGet(c.byref(dev), i)
            and not drv.cuDeviceGetAttribute(c.byref(major), 75, dev) and major.value >= 8):
        sys.exit(0)
sys.exit(1)
'''
    try:
        return subprocess.run([sys.executable, '-ISB', '-c', probe], env=env, timeout=8,
                              stderr=subprocess.DEVNULL, cwd=env['TMPDIR']).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _managed_linux():
    # Legacy deployments without a managed root keep their original paths.
    return (sys.platform == 'linux' and bool(os.environ.get('HIGHLIGHT_RUNTIME_ROOT'))
            and os.getenv('HIGHLIGHT_PORTABLE') != '1')


def can_install_ai():
    """Local UI gate. Never replace or merge a partial/external installation."""
    if sys.platform in ('win32', 'darwin'):
        from . import native_bundle
        return native_bundle.available()
    if not _managed_linux() or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        return False
    try:
        _platform()
        _safe(Path(os.environ['HIGHLIGHT_RUNTIME_ROOT']))
        home = _safe(data_root())
        return not any(os.path.lexists(home / d) for d in (
            '.venv-wemm', '.venv-transnet', '.ai-repair-ready')) and not ai_busy()
    except (ValueError, RuntimeError, OSError):
        return False


def transnet_python():
    """Detect the isolated worker without executing its Python or importing torch."""
    if os.getenv('HIGHLIGHT_PORTABLE') == '1':
        return None
    if _apple_silicon():
        # Unlike Linux, this wheel and its bundled weights were verified as
        # part of the same native environment. Never borrow an Intel prefix.
        if 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            return None
        try:
            home = _active_home(data_root())
            _verified_mode(home)
            return _wemm_at(home)
        except (OSError, RuntimeError, ValueError, StartupError):
            return None
    if sys.platform != 'linux':
        return None
    home = _active_home(data_root())
    managed = _managed_linux()
    if not managed and ('HIGHLIGHT_RUNTIME_ROOT' in os.environ or 'HIGHLIGHT_WEMM_PYTHON' in os.environ):
        return None
    if not managed or needs_worker_python():
        # Inferring the default root or crossing ABIs needs a verified pair,
        # not e.g. a lone TransNet venv linked to the wrong base Python.
        try:
            _verified_mode(home)
        except (OSError, RuntimeError, ValueError, StartupError):
            return None
    return _transnet_at(home)


def _transnet_at(home):
    from importlib.machinery import PathFinder
    try:
        root = _safe(home / '.venv-transnet')
        python = _safe(root / 'bin') / 'python'  # venv symlink; do not resolve it
        site = _safe(root / 'lib/python3.12/site-packages')
        if (not python.is_file() or not os.access(python, os.X_OK) or not python.stat().st_size
                or not _safe(root / 'pyvenv.cfg').is_file() or os.path.lexists(root / '.installing')):
            return None
        for name in ('torch', 'transnetv2_pytorch', 'ffmpeg', 'numpy', 'tqdm'):
            spec = PathFinder.find_spec(name, [str(site)])
            if not spec or not spec.origin or not _safe(Path(spec.origin)).is_file():
                return None
        return python
    except (OSError, ImportError, ValueError):
        pass
    return None


@contextmanager
def _ai_lock(home, *, probe=False):
    import fcntl
    if sys.platform == 'darwin':
        # Some Mac filesystems do not support flock on a directory.
        flags = os.O_RDONLY if probe else os.O_RDWR | os.O_CREAT
        fd = os.open(home / '.wemm-lock', flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    else:
        fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if sys.platform == 'darwin' and not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('运行库安装锁异常。')
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if probe else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise InstallError('busy') from None
        yield
    finally:
        os.close(fd)


def ai_busy():
    """Observe another installer without creating a lock or touching a venv."""
    from .native_bundle import _safe as safe_home
    home = safe_home(data_root())
    if sys.platform == 'win32':
        import _winapi
        from .win_media import _open
        # A live O_TEMPORARY lock denies the read-only sharing mode. A
        # leftover ordinary file must neither be removed nor waited on forever.
        try:
            _winapi.CloseHandle(_open(home / '.wemm-installing', folder=False))
        except FileNotFoundError:
            return False
        except OSError as exc:
            if exc.winerror == 32:  # ERROR_SHARING_VIOLATION
                return True
            raise
        raise InstallError('exists')
    try:
        with _ai_lock(home, probe=True):
            return False
    except FileNotFoundError:
        return False
    except InstallError:
        return True


def ai_state():
    """A Python executable alone is not evidence of a completed installation."""
    if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        return 'external'
    if ai_busy():
        return 'busy'
    return _inspect_worker(_active_home(data_root()))[0]


def _inspect_worker(home):
    """Report state and reusable mode together, without importing worker code."""
    from .native_bundle import _safe as safe_path
    root = safe_path(home / '.venv-wemm')
    if os.path.lexists(root / '.installing'):
        return 'incomplete', None
    if not os.path.lexists(root):
        if sys.platform == 'linux' and os.path.lexists(home / '.venv-transnet'):
            return 'incomplete', None
        return 'missing', None
    marker = safe_path(root / '.highlight-verified')
    verified = marker.is_file()
    if not verified and (os.path.lexists(marker) or not _legacy_native(root)):
        return 'existing', None
    python = _wemm_at(home)
    safe_path(python.parent)
    if sys.platform == 'win32' or _apple_silicon():
        safe_path(python)
    site = root / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3.12/site-packages')
    if (not python.is_file() or not os.access(python, os.X_OK) or not python.stat().st_size
            or (sys.platform != 'darwin' and not safe_path(root / 'pyvenv.cfg').is_file())
            or (sys.platform == 'darwin' and not python.resolve().is_relative_to(root))
            or any(not safe_path(site / pkg / '__init__.py').is_file()
                   for pkg in ('torch', 'torchvision', 'transformers', 'safetensors', 'av',
                               'scipy', 'psutil', 'accelerate', 'numpy', 'PIL', 'tokenizers'))
            or not (safe_path(site / 'soundfile.py').is_file()
                    or safe_path(site / 'soundfile/__init__.py').is_file())):
        return 'incomplete', None
    if not verified:
        return 'legacy', None
    try:
        return 'ready', _installed_mode(home)
    except InstallError:
        return 'incomplete', None


def _legacy_native(root):
    # This identifies candidates for a NEW install, never trusted executables.
    # The old native installer used micromamba or direct, pinned wheel URLs.
    from .native_bundle import _safe as safe
    try:
        if sys.platform == 'darwin' and not _apple_silicon():
            return safe(root / 'conda-meta/history').is_file() and _torch_mode(root) == 'cpu'
        if sys.platform == 'win32' and safe(root / 'pyvenv.cfg').is_file():
            mode = _torch_mode(root)
            tag = 'cu128' if mode == 'cuda' else 'cpu'
            site = safe(root / 'Lib/site-packages')
            vision = site / f'torchvision-0.25.0+{tag}.dist-info'
            return (list(site.glob('torchvision-*.dist-info', case_sensitive=False)) == [vision]
                    and safe(vision / 'direct_url.json').is_file())
    except (OSError, RuntimeError, ValueError, StartupError):
        pass
    return False


def _torch_mode(root):
    # Old .highlight-verified files are empty. Read only the directory names
    # of the locked packages, never import torch or run the existing interpreter.
    from .native_bundle import _safe as safe
    site = safe(root / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3.12/site-packages'))

    def unique_info(name):
        infos = list(site.glob(f'{name}-*.dist-info', case_sensitive=False))
        if len(infos) != 1 or not safe(infos[0]).is_dir():
            raise InstallError('verify')
        return infos[0].name

    if sys.platform == 'darwin':
        # Intel conda and arm64 PyPI use the same untagged versions. Reject
        # the wrong prefix type even if both version strings happen to match.
        from .native_bundle import _plan, _apple_receipt
        records, _, expected = _plan('darwin', 'cpu')
        if _apple_silicon():
            try:
                receipt = _apple_receipt(root, records)
                with safe(root / '.highlight-verified').open('rb') as stream:
                    if stream.read(len(receipt) + 1) != receipt:
                        raise InstallError('verify')
            except (OSError, ValueError) as exc:
                raise InstallError('verify') from exc
        elif os.path.lexists(root / 'pyvenv.cfg') or (
                (root / '.highlight-verified').is_file() and safe(root / '.highlight-verified').stat().st_size):
            raise InstallError('verify')
        pins = dict(pin.split('==') for pin in expected)
        for name in ('torch', 'torchvision'):
            if name not in pins or unique_info(name) != f'{name}-{pins[name]}.dist-info':
                raise InstallError('verify')
        return 'cpu'
    info = unique_info('torch')
    tag = 'cu128' if sys.platform == 'win32' else 'cu129'
    for mode, build in (('cpu', 'cpu'), ('cuda', tag)):
        if info == f'torch-2.10.0+{build}.dist-info':
            return mode
    raise InstallError('verify')


def _installed_mode(home):
    mode = _torch_mode(home / '.venv-wemm')
    if sys.platform == 'linux':
        other = _transnet_at(home)
        if other is None or _torch_mode(other.parents[1]) != mode:
            raise InstallError('verify')
        linked = [p for p in (_wemm_at(home), other) if p.is_symlink()]
        if needs_worker_python():
            # A 3.13+ editor is not the creator of either 3.12 venv. Check
            # both original interpreter records, never execute them to probe.
            if linked and (len(linked) != 2 or not linked[0].samefile(linked[1])
                           or not all(_linked_worker(p) for p in linked)):
                raise InstallError('verify')
        elif any(not p.samefile(sys._base_executable) for p in linked):
            raise InstallError('verify')
    return mode


def _linked_worker(python):
    cfg = _safe(python.parents[1] / 'pyvenv.cfg')
    try:
        with cfg.open('rb') as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            return False
        values = {}
        for line in raw.decode('utf-8').splitlines():
            key, _, value = line.partition(' = ')
            if key in ('version', 'executable', 'home'):
                if key in values:
                    return False
                values[key] = value
        exe = Path(values['executable'])
        home = Path(values['home'])
        return (bool(re.fullmatch(r'3\.12\.\d+', values['version']))
                and exe.is_absolute() and home.is_absolute() and exe.name == 'python3.12'
                and python.samefile(_safe(exe)) and python.samefile(home / 'python3.12'))
    except (OSError, ValueError, KeyError):
        return False


def _verified_mode(home):
    _, mode = _inspect_worker(home)
    if mode is None:
        raise InstallError('verify')
    return mode


def _slots(name):
    return _REPAIR_SLOTS if name == '.ai-repair' else (name,)


def _committed(home, name):
    """A slot is inert until its own verification marker is linked into place."""
    from .native_bundle import _safe as safe
    try:
        receipt = safe(home / (name + '-ready')).lstat()
        if not stat.S_ISREG(receipt.st_mode) or receipt.st_nlink != 2:
            return home
        for candidate in _slots(name):
            slot = home / candidate
            try:
                marker = safe(slot / '.venv-wemm/.highlight-verified').lstat()
            except (OSError, ValueError, StartupError):
                continue  # An unrelated directory need not contain a worker.
            if not os.path.samestat(receipt, marker) or os.path.lexists(slot / '.wemm-installing'):
                continue
            mode = _verified_mode(slot)
            if name == '.ai-repair' or (mode == 'cuda' and _verified_mode(home) == 'cpu'):
                return slot
    except (OSError, RuntimeError, ValueError, StartupError):
        pass  # A broken optional upgrade must never break the primary worker.
    return home


def _active_home(home):
    """A repaired CPU worker can itself receive a later CUDA upgrade."""
    if (sys.platform not in ('win32', 'linux', 'darwin') or os.getenv('HIGHLIGHT_PORTABLE') == '1'
            or 'HIGHLIGHT_WEMM_PYTHON' in os.environ):
        return home
    base = _committed(home, '.ai-repair')
    return base if sys.platform == 'darwin' else _committed(base, '.ai-cuda')


def _publish_worker(base, name, mode, offline, cache, progress):
    # Venv paths are embedded in scripts. The parent owns the install lock;
    # the isolated child owns creation, probing and rollback of the new venv.
    from . import native_bundle as native
    safe = native._safe
    receipt = safe(base / (name + '-ready'))
    _require_new(receipt)
    for candidate in _slots(name):
        slot = safe(base / candidate)
        if not os.path.lexists(slot):
            slot.mkdir(mode=0o700)  # Exclusive even if another creator raced us.
            break
        if not slot.is_dir():
            raise InstallError('verify')
    else:
        raise InstallError('exists')
    original = slot.lstat()
    mac_lock = None
    try:
        with ExitStack() as pins:
            native._directory(pins, slot, create=False)
            if sys.platform == 'darwin':
                # flock leaves a file behind. Own it so a failed download
                # doesn't permanently occupy the one-shot repair slot.
                lock = slot / '.wemm-lock'
                with lock.open('xb') as out:
                    mac_lock = os.fstat(out.fileno())
            result = _isolated(mode, offline, cache, progress, target_home=slot)
            if (result != mode or not os.path.samestat(original, safe(slot).lstat())
                    or os.path.lexists(slot / '.wemm-installing') or _verified_mode(slot) != mode
                    or (name == '.ai-cuda' and _verified_mode(base) != 'cpu')):
                raise InstallError('verify')
            marker = safe(slot / '.venv-wemm/.highlight-verified')
            if marker.lstat().st_nlink != 1:
                raise InstallError('verify')
            os.link(marker, safe(receipt))
    except BaseException:
        try:
            if os.path.samestat(original, safe(slot).lstat()):
                if mac_lock is not None and os.path.samestat(mac_lock, lock.lstat()):
                    with _ai_lock(slot):
                        lock.unlink()
                slot.rmdir()  # Empty after normal child rollback; never recurse.
        except (OSError, RuntimeError, ValueError, StartupError):
            pass
        raise
    return mode


def _reuse_or_upgrade(home, *, offline, bundle, requested='auto', progress=None):
    from . import native_bundle as native
    safe = native._safe
    runtime = safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', home)))
    cache = safe(Path(bundle).expanduser().absolute() if bundle is not None else home / 'offline')
    _outside_workers(home, runtime, cache)
    with ExitStack() as stack:
        native._directory(stack, home, create=True)
        stack.enter_context(native._install_lock(home))
        active = _active_home(home)
        state, current = _inspect_worker(active)
        if current is None:
            if requested != 'repair' and not (requested == 'auto' and state == 'legacy'):
                raise InstallError(state if state in ('existing', 'legacy') else 'incomplete') from None
            _require_worker_python()
            requested = 'auto'
            (progress or _print_stage)('正在另建独立 PyTorch 环境，保留原目录。')
        if requested == 'repair':
            return current  # Already verified: repair is idempotent.
        if requested != 'auto':
            if current != requested:
                _require_worker_python()
                raise InstallError('conflict')
            return current
        if current == 'cuda':
            return 'cuda'  # The locked CUDA wheel also supports CPU inference.
        if _apple_silicon() and current == 'cpu':
            return current  # No CUDA upgrade; the same wheel includes MPS.
        if needs_worker_python():
            (progress or _print_stage)('复用已校验的 CPU 运行库。升级到 CUDA 请在 CPython 3.12 环境中运行 '
                                       'python -m highlight_agent.bootstrap --auto。')
            return current
        mode = 'cpu'
        if sys.platform != 'darwin':
            with tempfile.TemporaryDirectory(dir=home, prefix='.bootstrap-') as tmp:
                env = native._env(Path(tmp)) if sys.platform == 'win32' else _env(Path(tmp), offline)
                if _cuda(env):
                    mode = 'cuda'
        if current == mode:
            return 'cpu'
        name = '.ai-repair' if current is None else '.ai-cuda'
        return _publish_worker(active, name, mode, offline, cache, progress or _print_stage)


def _print_stage(text):
    print(text, flush=True)


def _ensure_ai(mode, *, offline, bundle, progress=None):
    """Install if missing. Inspect and publish replacements under the home lock."""
    from . import native_bundle as native
    if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        raise InstallError('external')
    if sys.platform == 'linux':
        _platform(editor=True)  # Reuse doesn't require the creating interpreter.
        home = native._safe(data_root())
    else:
        home, _ = native._roots()
    if ai_busy():
        raise InstallError('busy')
    if (not os.path.lexists(home / '.venv-wemm') and not os.path.lexists(home / '.ai-repair-ready')
            and not (sys.platform == 'linux' and os.path.lexists(home / '.venv-transnet'))):
        _require_worker_python()
        return install_ai('auto' if mode == 'repair' else mode, offline=offline, bundle=bundle, progress=progress)
    return _reuse_or_upgrade(home, offline=offline or offline_requested(), bundle=bundle,
                             requested=mode, progress=progress)


def _editor_without_ai(mode):
    """Only an automatic editor install may finish without a new cp312 worker."""
    if not needs_worker_python() or ai_state() != 'missing':
        return False
    if mode != 'auto':
        raise InstallError('worker-abi')
    print('仅安装了编辑器，未安装 PyTorch。' + _AI_PYTHON + '。', flush=True)
    return True


def prepare_initial_ai(mode='auto', *, offline=False, bundle=None, prepare_only=False, required=False):
    """Prepare or reuse a worker after the editor has committed independently."""
    external = os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ
    explicit = mode in ('cpu', 'cuda', 'repair')
    if external and explicit:
        raise InstallError('external')
    if required or explicit:
        offline = offline or offline_requested()
    if (mode == 'editor-only' or external
            or (mode == 'auto' and os.getenv('HIGHLIGHT_AUTO_RUNTIME') == '0')
            or (offline_requested() and not offline)):
        print('已跳过自动准备 PyTorch，未修改独立环境。')
        return 'editor-only'
    if prepare_only:
        return _install(mode, offline=offline, bundle=bundle, prepare_only=True)
    os.environ.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(data_root()))
    if _editor_without_ai(mode):
        return 'editor-only'
    if mode == 'repair' or not can_install_ai():
        state = ai_state()
        if required or mode != 'auto' or state in ('ready', 'legacy'):
            return _ensure_ai(mode, offline=offline, bundle=bundle, progress=_print_stage)
        print((error_message(state) if state in _ERRORS else '未修改独立 PyTorch 环境') + '。')
        return 'editor-only'
    return install_ai(mode, offline=offline, bundle=bundle, progress=_print_stage)


def _install(mode, *, offline, bundle, source=None, prepare_only=False):
    if mode not in ('auto', 'cpu', 'cuda', 'editor-only'):
        raise ValueError('无效模式')
    # The source editor installer has separate Linux/Mac locks. The installed
    # command prepares just the native worker, never a Linux editor/TransNet.
    if not source and sys.platform in ('win32', 'darwin') and mode != 'editor-only':
        from . import native_bundle
        return native_bundle.install(mode, offline=offline, bundle=bundle, prepare_only=prepare_only)
    if sys.platform == 'win32':
        raise RuntimeError('Windows 请用 pip 安装编辑器，再用 python -m highlight_agent.bootstrap 安装 AI。')
    system = _platform(editor=bool(source) or mode == 'editor-only')
    if system == 'darwin' and (mode == 'cuda' or (not source and not prepare_only)):
        raise RuntimeError('Mac 不支持 CUDA，请使用 --auto。')
    home = _safe(data_root())
    runtime = _safe(Path(os.environ.get('HIGHLIGHT_RUNTIME_ROOT', home)))
    cache = _safe(Path(bundle).expanduser().absolute() if bundle is not None else home / 'offline')
    _outside_workers(home, runtime, cache)
    if source and mode != 'editor-only':
        # A source editor and its optional AI environment are separate
        # transactions. A runtime failure must not remove a working editor.
        _install('editor-only', offline=offline, bundle=cache, source=source, prepare_only=prepare_only)
        if prepare_only and mode == 'auto' and needs_worker_python():
            print('仅准备了编辑器离线包。准备 AI 离线包请用 CPython 3.12。')
            return 'editor-only'
        if (prepare_only and system == 'darwin' and offline and mode == 'auto'
                and not (cache / _mac_bundle()).is_dir()):
            print('离线包仅含编辑器，已跳过 PyTorch。')
            return 'editor-only'
        return prepare_initial_ai(mode, offline=offline, bundle=cache, prepare_only=prepare_only,
                                  required=not prepare_only)
    ai = mode != 'editor-only'
    if ai:
        if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
            raise RuntimeError('便携版或外置解释器模式下不安装独立运行库。')
        from . import ai_bundle as backend
    worker_dir = home / '.venv-wemm'
    editor_dir = source / '.venv' if source else home / '.venv-transnet'
    if not prepare_only:
        for path in ([editor_dir, worker_dir] if ai else [editor_dir]):
            _require_new(path)
            if any(p.is_relative_to(path) for p in (home, runtime, cache)):
                raise ValueError('数据、运行库和离线包不能位于虚拟环境内。')
    if offline and not cache.is_dir():
        raise FileNotFoundError(f'离线包目录不存在：{cache}，未联网。')
    from .media_tools import private_dir
    try:
        private_dir(home)
    except StartupError as exc:
        raise RuntimeError(str(exc)) from exc
    with tempfile.TemporaryDirectory(dir=home, prefix='.bootstrap-') as scratch, ExitStack() as stack:
        if ai and not prepare_only:
            stack.enter_context(_ai_lock(home))
            _require_new(editor_dir)
            _require_new(worker_dir)
        env = _env(Path(scratch), offline)
        if ai:
            _stage('select')
        pip, wheels = _wheels(cache, system, offline, editor=bool(source or prepare_only))
        if ai:
            if mode == 'auto':
                mode = 'cuda' if _cuda(env) else 'cpu'
            _stage(mode)
            result = backend.prepare(mode=mode, cache=cache, offline=offline, pip=pip, env=env)
            if result != mode:
                raise RuntimeError('AI 运行库模式与所选安装模式不符。')
        if prepare_only:
            return mode
        editor = stack.enter_context(_venv(editor_dir, env, installing=ai))
        if source:
            _install_editor(source, editor, env, pip, wheels)
        _defaults(editor, home, runtime, worker=ai)  # TransNet when building the AI pair
        if ai:
            _stage('install')
            worker = stack.enter_context(_venv(worker_dir, env, installing=True))
            created = [(p, p.lstat()) for p in (editor_dir, worker_dir)]
            _defaults(worker, home, runtime, worker=True)
            backend.install(mode=mode, cache=cache, pip=pip, env=env, editor=editor,
                            worker=worker, runtime_root=runtime)
            _stage('verify')
            probe_env = dict(env, CUDA_VISIBLE_DEVICES='', TORCH_COMPILE_DISABLE='1',
                             TORCH_DEVICE_BACKEND_AUTOLOAD='0', HF_HUB_DISABLE_TELEMETRY='1')
            _run(editor, probe_env, '-c', 'import torch, ffmpeg, numpy, tqdm, transnetv2_pytorch')
            _run(worker, probe_env, '-c', 'import torch, torchvision, av, scipy, soundfile, psutil, accelerate; '
                 'from transformers import AutoModelForImageTextToText, AutoProcessor')
            if not all(os.path.samestat(info, path.lstat()) for path, info in created):
                raise ValueError('独立环境目录已更换。')
            (worker_dir / '.highlight-verified').touch(exist_ok=False)
            (editor_dir / '.installing').unlink()
            (worker_dir / '.installing').unlink()
    return mode


def _installer_main():
    # This runs ONLY inside a fresh interpreter. Keep a private, non-inherited
    # status pipe. Even nested pip/micromamba processes get null stdio.
    global _events
    _events = os.dup(1)
    os.dup2(2, 1)
    try:
        mode = install_ai(sys.argv[2], offline=sys.argv[3] == '1', bundle=sys.argv[4] or None)
    except Exception as exc:
        _send('error:' + _reason(exc))
        return 1
    _send('done:' + mode)
    return 0


def _isolated(mode, offline, bundle, progress, *, target_home=None):
    # Do not redirect the editor's global stdout/stderr, even temporarily.
    # The installer owns all temporary paths and the cross-process lock, so
    # quitting the editor does not abandon a half-written environment.
    package = Path(__file__).resolve().parents[1]
    args = [sys.executable, '-IB', '-X', 'utf8', '-c',
            'import sys; sys.path.insert(0,sys.argv[1]); '
            'from highlight_agent.bootstrap import _installer_main; raise SystemExit(_installer_main())',
            package, mode, '1' if offline else '0', str(Path(bundle).expanduser().absolute()) if bundle else '']
    home = str(target_home or data_root())
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'SystemDrive', 'PROCESSOR_ARCHITECTURE',
                                          'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                                          'HIGHLIGHT_RUNTIME_ROOT', 'HIGHLIGHT_PORTABLE', 'HIGHLIGHT_WEMM_PYTHON')
           if key in os.environ}
    if target_home is not None:
        env.setdefault('HIGHLIGHT_RUNTIME_ROOT', str(data_root()))
    env.update(HIGHLIGHT_HOME=home, HOME=home, USERPROFILE=home, LANG='C.UTF-8', PATH=os.defpath)
    if sys.platform == 'win32':
        env['PATH'] = str(Path(env['SystemRoot']) / 'System32')
    result, reason = None, 'subprocess'
    with subprocess.Popen(args, cwd=package, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, close_fds=True, start_new_session=os.name == 'posix',
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        for line in proc.stdout:
            key = line.strip().decode('ascii', 'replace')
            if key in _STAGES:
                progress(_STAGES[key])
            elif key in ('done:cpu', 'done:cuda'):
                result = key[5:]
            elif key.startswith('error:') and key[6:] in _ERRORS:
                reason = key[6:]
        if proc.wait() or result is None:
            raise InstallError(reason)
    return result


def install_ai(mode='auto', *, offline=False, bundle=None, progress=None):
    """Prepare isolated local AI dependencies, without changing the editor.

    With a progress sink, run in a separate, quiet installer process.
    Returns 'cpu' or 'cuda'; propagates installation errors. Never fetches weights.
    """
    if mode not in ('auto', 'cpu', 'cuda'):
        raise ValueError('请选择 auto、cpu 或 cuda。')
    if os.getenv('HIGHLIGHT_PORTABLE') == '1' or 'HIGHLIGHT_WEMM_PYTHON' in os.environ:
        raise RuntimeError('便携版或外置解释器模式下不安装独立运行库。')
    offline = offline or offline_requested()
    if progress is not None:
        _require_worker_python()  # Don't even start the installer subprocess.
        return _isolated(mode, offline, bundle, progress)
    return _install(mode, offline=offline, bundle=bundle)


def main(argv=None, *, source=None):
    parser = argparse.ArgumentParser(
        description=('可选：从源码新建独立编辑器环境。' if source else
                     '可选：为已安装的编辑器准备独立 AI 运行库，不重装当前环境。') +
                    '不下载 WeMM 和 ViCLIP 权重。Windows 自动选择 CUDA 12.8 / CPU，Linux 选择 CUDA 12.9 / CPU，'
                    'Intel Mac 使用 CPU；Apple Silicon 使用原生 CPython 3.12 安装 CPU / MPS 共用包。', allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    for mode, message in [('auto', '按兼容驱动和可见显卡选择版本；加装显卡后可再次执行'), ('cpu', '使用非 CUDA 包（Apple Silicon 同包支持 MPS；强制 CPU 请在编辑器中选择）'),
                          ('cuda', '指定 CUDA 运行库，Windows 12.8、Linux 12.9，也可使用 CPU'),
                          ('editor-only', '仅编辑器，跳过 AI；已装软件仅准备离线包')]:
        modes.add_argument('--' + mode, dest='mode', action='store_const', const=mode, help=message)
    if not source:
        modes.add_argument('--repair', dest='mode', action='store_const', const='repair',
                           help='保留原目录，自动选择设备并另建独立运行库；已有校验通过的环境则复用')
    parser.add_argument('--offline', action='store_true', help='仅校验并使用本地依赖，不联网')
    parser.add_argument('--bundle', type=Path, help='依赖包目录，默认在用户数据目录下的 offline')
    parser.add_argument('--prepare-only', action='store_true', help='只准备离线包，不创建环境')
    args = parser.parse_args(argv)
    mode = args.mode or 'auto'
    if mode == 'repair' and args.prepare_only:
        parser.error('--repair 不能与 --prepare-only 同用')
    prepare_only = args.prepare_only or (not source and mode == 'editor-only')
    try:
        offline = args.offline or offline_requested()
        if not source and not prepare_only:
            mode = _ensure_ai(mode, offline=offline, bundle=args.bundle)
        else:
            mode = _install(mode, offline=offline, bundle=args.bundle,
                            source=source, prepare_only=prepare_only)
    except KeyboardInterrupt:
        print('已取消。', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, ImportError, StartupError) as exc:
        reason = _reason(exc)
        message = error_message(reason)
        if reason == 'worker-abi' and mode == 'repair':
            message = message.replace('--auto', '--repair')
        if source and reason == 'worker-abi' and not prepare_only:
            print('已保留编辑器，未安装 PyTorch。', file=sys.stderr)
        print('安装停止：' + message + '。', file=sys.stderr)
        return 1
    if prepare_only:
        print(f'已校验本机依赖包（{mode}）。请连同同版源码保存，重装时指定 --offline 和相同模式。')
    else:
        if source:
            commands = source / '.venv/bin'
            print('启动编辑器：', shlex.quote(str(commands / 'highlight-agent')))
            print('命令行帮助：', shlex.quote(str(commands / 'highlight')), '--help')
        if mode != 'editor-only':
            print(f'{runtime_label(mode)} 运行库已就绪。请重启编辑器，按需在「设置 → 通用 → 本地模型」下载权重。')
    return 0


if __name__ == '__main__':
    if sys.platform == 'win32':
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())