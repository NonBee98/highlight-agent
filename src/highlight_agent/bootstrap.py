"""Hash-locked offline bundles and isolated AI environments. No work on import."""
from contextlib import contextmanager
import errno
import hashlib
import http.client
import importlib.util
import os
from pathlib import Path
import platform
import re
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


# Only allowlisted events may cross the installer pipe into the editor.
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
    'disabled': 'HIGHLIGHT_AUTO_RUNTIME=0 禁用了自动安装。请取消该设置后重试，或仅安装编辑器',
    'editor': '编辑器依赖或安装路径检查失败。请在同一虚拟环境重新安装编辑器并运行 python -m pip check',
    'media': 'FFmpeg/ffprobe 校验或 MP4 读写失败。请检查媒体工具安装和用户数据目录权限',
    'smart-cut': '智能镜头切运行库未通过校验，请检查离线包或重新安装独立运行库',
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


# Release lock: only these exact files and SHA-256 digests are trusted.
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


# The Windows -S preflight must not load additional, unchecked source modules.
def _editor_records(system):
    from .installer_source import editor_records
    return editor_records(system)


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
    from .installer_source import wheels
    return wheels(cache, system, offline, editor=editor)


def _run(python, env, *args, cwd=None):
    subprocess.run([python, '-IB', *args], env=env, cwd=cwd or env['TMPDIR'], check=True)


def _minimal_venv(path):
    from .installer_source import minimal_venv
    return minimal_venv(path)


def _venv(path, env, *, installing=False):
    from .installer_source import venv
    return venv(path, env, installing=installing)


def _install_wheels(python, env, pip, wheels):
    from .installer_source import install_wheels
    return install_wheels(python, env, pip, wheels)


def _install_editor(source, python, env, pip, wheels):
    from .installer_source import install_editor
    return install_editor(source, python, env, pip, wheels)


def _defaults(python, home, runtime_root, *, worker=False):
    from .installer_source import defaults
    return defaults(python, home, runtime_root, worker=worker)


def _cuda(env):
    from .installer_runtime import cuda_available
    return cuda_available(env)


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
    from . import installer_runtime
    return installer_runtime.transnet_python()


def _transnet_at(home):
    from .installer_runtime import transnet_at
    return transnet_at(home)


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


def _dist_infos(site, name):
    # Count all matches, including files and case variants, before trusting a directory.
    pattern = re.compile(rf'{re.escape(name)}-.*\.dist-info', re.IGNORECASE | re.DOTALL)
    try:
        return [entry for entry in site.iterdir() if pattern.fullmatch(entry.name)]
    except OSError as exc:
        raise InstallError('verify') from exc


def _legacy_native(root):
    # Legacy metadata permits a fresh install, never execution of the old one.
    from .native_bundle import _safe as safe
    try:
        if sys.platform == 'darwin' and not _apple_silicon():
            return safe(root / 'conda-meta/history').is_file() and _torch_mode(root) == 'cpu'
        if sys.platform == 'win32' and safe(root / 'pyvenv.cfg').is_file():
            mode = _torch_mode(root)
            tag = 'cu128' if mode == 'cuda' else 'cpu'
            site = safe(root / 'Lib/site-packages')
            vision = site / f'torchvision-0.25.0+{tag}.dist-info'
            return (_dist_infos(site, 'torchvision') == [vision]
                    and safe(vision / 'direct_url.json').is_file())
    except (OSError, RuntimeError, ValueError, StartupError):
        pass
    return False


def _torch_mode(root):
    # Old receipts are empty. Inspect metadata without executing the worker.
    from .native_bundle import _safe as safe
    site = safe(root / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3.12/site-packages'))

    def unique_info(name):
        infos = _dist_infos(site, name)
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
    from .installer_runtime import linked_worker
    return linked_worker(python)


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
    from .installer_runtime import publish_worker
    return publish_worker(base, name, mode, offline, cache, progress)


def _reuse_or_upgrade(home, *, offline, bundle, requested='auto', progress=None):
    from .installer_runtime import reuse_or_upgrade
    return reuse_or_upgrade(home, offline=offline, bundle=bundle, requested=requested, progress=progress)


def _print_stage(text):
    print(text, flush=True)


def _ensure_ai(mode, *, offline, bundle, progress=None):
    from .installer_runtime import ensure_ai
    return ensure_ai(mode, offline=offline, bundle=bundle, progress=progress)


def _editor_without_ai(mode, *, required=False):
    """The optional setup API may skip an unsupported worker, not a full install."""
    if not needs_worker_python() or ai_state() != 'missing':
        return False
    if required or mode != 'auto':
        raise InstallError('worker-abi')
    print('仅安装了编辑器，未安装 PyTorch。' + _AI_PYTHON + '。', flush=True)
    return True


def prepare_initial_ai(mode='auto', *, offline=False, bundle=None, prepare_only=False, required=False):
    """Prepare or reuse a worker after the editor has committed independently."""
    from . import installer_source
    return installer_source.prepare_initial_ai(mode, offline=offline, bundle=bundle,
                                               prepare_only=prepare_only, required=required)


def _install(mode, *, offline, bundle, source=None, prepare_only=False):
    if mode not in ('auto', 'cpu', 'cuda', 'editor-only'):
        raise ValueError('无效模式')
    if not source and sys.platform in ('win32', 'darwin') and mode != 'editor-only':
        from . import native_bundle
        return native_bundle.install(mode, offline=offline, bundle=bundle, prepare_only=prepare_only)
    if sys.platform == 'win32':
        raise RuntimeError('Windows 请用 pip 安装编辑器，再用 python -m highlight_agent.bootstrap 安装 AI。')
    from . import installer_source
    return installer_source.install(mode, offline=offline, bundle=bundle,
                                    source=source, prepare_only=prepare_only)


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
    from .installer_cli import run_isolated
    return run_isolated(mode, offline, bundle, progress, target_home=target_home)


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
    from . import installer_cli
    return installer_cli.main(argv, source=source)


if __name__ == '__main__':
    if sys.platform == 'win32':
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())
