import ipaddress
from urllib.parse import urlsplit


def _local_editor(request):
    """只有本机同源页面可以浏览工程或写入应用目录。不信任代理转发的地址。"""
    try:
        origin = urlsplit(request.headers.get("origin", ""))
        host = request.headers.get("host", "").lower()
        return (ipaddress.ip_address(request.client.host).is_loopback
                and origin.scheme in ("http", "https") and origin.netloc.lower() == host
                and origin.hostname in {"localhost", "127.0.0.1", "::1"})
    except (ValueError, AttributeError, TypeError):
        return False


def _model_session(request):
    session = getattr(request, 'session_hash', None)
    if type(session) is str and session.strip() and _local_editor(request):
        return session
