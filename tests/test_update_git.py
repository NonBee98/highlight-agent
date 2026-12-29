"""Offline GitHub rate-limit regression. Fixtures use the public git-upload-pack wire format."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import ssl
import struct
import unittest
from unittest.mock import patch, Mock
import zipfile
import zlib
from highlight_agent import update_source as u


def packet(raw):
    return b'%04x' % (len(raw) + 4) + raw


def oid(kind, body):
    return hashlib.sha1(kind + b' %d\0' % len(body) + body, usedforsecurity=False).digest()


def git_example():
    spec = (Path(__file__).parents[1] / 'pyproject.toml').read_bytes()
    files = {key: spec if key == 'pyproject.toml' else key.encode() for key in u.METADATA}
    files['src/highlight_agent/hello.py'] = b'plain test data'
    files['scripts/test.sh'] = b'echo test\n'
    def tree(prefix):
        names = {s[len(prefix):].split('/')[0] for s in files if s.startswith(prefix)}
        entries = []
        for name in sorted(names):
            path = prefix + name
            if path in files:
                mode = b'100755' if path.endswith('.sh') else b'100644'
                ref = oid(b'blob', files[path])
            else:
                mode = b'40000'
                ref = tree(path + '/')
            entries.append(mode + b' ' + name.encode() + b'\0' + ref)
        return oid(b'tree', b''.join(entries))
    tree_id = tree('').hex().encode()
    text = b'tree ' + tree_id + b'\nauthor Example <test@example.invalid> 1 +0000\n\nfixture\n'
    commit = oid(b'commit', text).hex().encode()
    head = packet(b'# service=git-upload-pack\n') + b'0000'
    head += packet(commit + b' HEAD\0no-progress shallow filter symref=HEAD:refs/heads/main object-format=sha1\n')
    head += packet(commit + b' refs/heads/main\n') + b'0000'
    size = len(text)
    header = bytes([0x90 | (size & 15), size >> 4])
    data = b'PACK' + struct.pack('>II', 2, 1) + header + zlib.compress(text)
    result = packet(b'shallow ' + commit) + b'00000008NAK\n' + data + hashlib.sha1(data, usedforsecurity=False).digest()
    def archive(change=None):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.comment = commit
            for path, value in files.items():
                info = zipfile.ZipInfo('highlight-agent-' + commit.decode() + '/' + path)
                info.external_attr = (0o100755 if path.endswith('.sh') else 0o100644) << 16
                z.writestr(info, value + (b'!' if path == change else b''))
        return buf.getvalue()
    return (spec, files, head, result, commit.decode(), tree_id.decode(), archive)


class ThrottledUpdater(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, HIGHLIGHT_OFFLINE='0', HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0'))
        self.spec, self.files, self.head, self.result, self.commit, self.tree, self.archive = git_example()
        self.current = u.tomllib.loads(self.spec.decode())['project']['version']
        if hasattr(u, '_api_retry_at'):
            self.enterContext(patch.object(u, '_api_retry_at', 0.))

    @contextmanager
    def connections(self, *, status=403, response=None, remaining='0', retry=None, discovery=None, changed=None):
        seen = []
        def connect(host, **kwargs):
            con = Mock()
            def request(method, path, body=None, headers=None):
                nonlocal seen
                seen.append((host, method, path))
                self.assertEqual(headers.get('Accept-Encoding'), 'identity')
                self.assertFalse(any(k.lower() in ('cookie', 'authorization') for k in headers))
                code, content, mime = 200, None, 'application/octet-stream'
                if host == 'api.github.com':
                    code, content = status, b'not a reply for display'
                elif host == 'github.com' and method == 'GET':
                    self.assertEqual(path, u.REPO + '.git/info/refs?service=git-upload-pack')
                    content = self.head if discovery is None else discovery
                    mime = 'application/x-git-upload-pack-advertisement'
                elif host == 'github.com' and method == 'POST':
                    self.assertEqual(path, u.REPO + '.git/git-upload-pack')
                    self.assertIn(b'want ' + self.commit.encode(), body)
                    self.assertIn(b'filter tree:0', body)
                    content = self.result if response is None else response
                    mime = 'application/x-git-upload-pack-result'
                elif host == 'raw.githubusercontent.com':
                    self.assertEqual(path, f'{u.REPO}/{self.commit}/pyproject.toml')
                    content = self.spec
                elif host == 'codeload.github.com':
                    self.assertEqual(path, f'{u.REPO}/zip/{self.commit}')
                    content = self.archive(changed)
                else:
                    self.fail((host, path))
                fields = {'content-length': str(len(content)), 'content-type': mime}
                if remaining is not None: fields['x-ratelimit-remaining'] = remaining
                if retry is not None: fields['retry-after'] = retry
                r = con.getresponse.return_value
                r.status = code
                r.getheader.side_effect = lambda k, default=None: fields.get(k.lower(), default)
                r.read1.side_effect = io.BytesIO(content).read
            con.request.side_effect = request
            return con
        with patch.object(u.http.client, 'HTTPSConnection', side_effect=connect):
            yield seen

    def test_exhausted_rest_api_checks_main_no_user_token_or_download(self):
        with self.connections() as seen:
            self.assertIsNone(u.discover(self.current))
            self.assertIsNone(u.discover(self.current))
        self.assertEqual(sum(h == 'api.github.com' for h, _, _ in seen), 1)
        self.assertNotIn('codeload.github.com', [x[0] for x in seen])
        self.assertTrue(all(m == 'GET' for _, m, _ in seen))

    def test_pin_and_reconstruct_the_entire_archive_on_quota(self):
        with self.connections(status=429, retry='20') as seen:
            r = u.discover('1.0.0')
            self.assertEqual(r.commit, self.commit)
            files, digest = u.download(r, lambda *_: None)
        self.assertEqual(files, {k:v for k,v in self.files.items() if not k.startswith('scripts/')})
        self.assertEqual(digest, hashlib.sha256(self.archive()).hexdigest())
        self.assertEqual(sum(h == 'api.github.com' for h, _, _ in seen), 1)

    def test_tree_quota_does_not_require_refetching_an_already_pinned_commit(self):
        release = u.Release(self.current, self.commit, self.tree, self.spec)
        with self.connections() as seen:
            files, _ = u.download(release, lambda *_: None)
        self.assertIn('src/highlight_agent/hello.py', files)
        self.assertNotIn('github.com', {host for host, _, _ in seen})

    def test_access_denied_is_not_a_rate_limit(self):
        with self.connections(remaining='36') as seen, self.assertRaises(u.Failure):
            u.discover('1.0.0')
        self.assertEqual(len(seen), 1)

    def test_do_not_retry_after_untrusted_tls(self):
        with patch.object(u.http.client, 'HTTPSConnection') as con:
            con.return_value.request.side_effect = ssl.SSLCertVerificationError('bad cert')
            with self.assertRaisesRegex(u.Failure, '证书'):
                u.discover('1.0.0')
            con.assert_called_once()

    def test_corrupt_or_ambiguous_references_fail(self):
        for bad in (self.head[:-1], self.head + self.head, self.head[:-4] + packet(b'c'*40 + b' refs/heads/main\n') + b'0000',
                    self.head.replace(b'refs/heads/main', b'refs/heads/test'), self.head.replace(b'001e', b'0001')):
            with self.subTest(bad=bad[:8]), self.connections(discovery=bad), self.assertRaises(u.Failure):
                u.discover('1.0.0')

    def test_corrupt_commit_or_archive_never_passes(self):
        for damaged in (self.result[:-1], self.result + b'!', self.result.replace(b'PACK', b'FAIL')):
            with self.connections(response=damaged), self.assertRaises(u.Failure):
                u.download(u.discover('1.0.0'), lambda *_: None)
        for path in ('scripts/test.sh', 'src/highlight_agent/hello.py'):
            with self.connections(changed=path), self.assertRaises(u.Failure):
                u.download(u.discover('1.0.0'), lambda *_: None)

if __name__ == '__main__':
    unittest.main()
