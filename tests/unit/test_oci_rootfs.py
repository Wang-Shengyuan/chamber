"""`chamber.environments.oci_rootfs` against a loopback fake OCI Distribution v2 registry.

The fake demands a bearer token (401 + `WWW-Authenticate` challenge), serves a multi-arch
index, redirects blob GETs to a "CDN" path that rejects forwarded `Authorization`
headers, and serves two gzipped layers exercising whiteouts. Nothing reaches the network.
"""

import gzip
import hashlib
import io
import json
import os
import socket
import stat
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from chamber.environments import oci_rootfs as oci

TOKEN = "fake-token-123"
REPO = "library/demo"


def _sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _tar(entries: list[tuple]) -> bytes:
    """entries: (name, kind, payload/linkname, mode); kind in file/dir/sym/lnk/chr."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, kind, payload, mode in entries:
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.mtime = 1_700_000_000
            if kind == "file":
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
                continue
            info.type = {
                "dir": tarfile.DIRTYPE,
                "sym": tarfile.SYMTYPE,
                "lnk": tarfile.LNKTYPE,
                "chr": tarfile.CHRTYPE,
            }[kind]
            if kind in ("sym", "lnk"):
                info.linkname = payload
            tar.addfile(info)
    return gzip.compress(raw.getvalue(), mtime=0)


LAYER1 = _tar(
    [
        ("etc", "dir", None, 0o755),
        ("etc/remove-me", "file", b"bye", 0o644),
        ("etc/shadow", "file", b"root:*:", 0o640),
        ("etc/os-release", "file", b'ID=debian\nVERSION_ID="12"\n', 0o644),
        ("usr", "dir", None, 0o755),
        ("usr/bin", "dir", None, 0o755),
        ("usr/bin/tool", "file", b"#!/bin/sh\necho tool\n", 0o700),
        ("usr/bin/tool2", "lnk", "usr/bin/tool", 0o700),
        ("usr/share", "dir", None, 0o700),
        ("usr/share/private.txt", "file", b"x", 0o600),
        ("bin", "sym", "usr/bin", 0o777),
        ("data", "dir", None, 0o755),
        ("data/old.txt", "file", b"old", 0o644),
        ("data/sub", "dir", None, 0o755),
        ("data/sub/older.txt", "file", b"older", 0o644),
        ("dev", "dir", None, 0o755),
        ("dev/null", "chr", None, 0o666),
        ("opt", "dir", None, 0o755),
    ]
)
LAYER2 = _tar(
    [
        ("etc/.wh.remove-me", "file", b"", 0o644),
        ("etc/added", "file", b"new", 0o644),
        ("data/.wh..wh..opq", "file", b"", 0o644),
        ("data/new.txt", "file", b"new", 0o644),
        ("bin/via-symlink", "file", b"through bin -> usr/bin", 0o755),
    ]
)
CONFIG = json.dumps(
    {
        "architecture": "amd64",
        "os": "linux",
        "config": {
            "Env": ["PATH=/usr/local/bin:/usr/bin:/bin", "LANG=C.UTF-8"],
            "Cmd": ["python3"],
            "WorkingDir": "/work",
        },
        "rootfs": {"type": "layers", "diff_ids": []},
    }
).encode()


def _manifest(layers: list[bytes]) -> bytes:
    return json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": oci.MT_OCI_MANIFEST,
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": _sha(CONFIG),
                "size": len(CONFIG),
            },
            "layers": [
                {
                    "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                    "digest": _sha(b),
                    "size": len(b),
                }
                for b in layers
            ],
        }
    ).encode()


class FakeRegistry:
    def __init__(self, layers: list[bytes] | None = None) -> None:
        self.layers = layers or [LAYER1, LAYER2]
        self.manifest = _manifest(self.layers)
        arm = _manifest([LAYER1])
        self.index = json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": oci.MT_OCI_INDEX,
                "manifests": [
                    {
                        "mediaType": oci.MT_OCI_MANIFEST,
                        "digest": _sha(arm),
                        "size": len(arm),
                        "platform": {"os": "linux", "architecture": "arm64", "variant": "v8"},
                    },
                    {
                        "mediaType": oci.MT_OCI_MANIFEST,
                        "digest": _sha(self.manifest),
                        "size": len(self.manifest),
                        "platform": {"os": "linux", "architecture": "amd64"},
                    },
                ],
            }
        ).encode()
        self.blobs = {_sha(b): b for b in [CONFIG, *self.layers]}
        self.manifests = {_sha(self.manifest): self.manifest, _sha(arm): arm}
        self.corrupt: set[str] = set()
        self.requests: list[str] = []
        self.cdn_auth_leaks = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.port}"

    def _handler(self):
        reg = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body=b"", headers=None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                reg.requests.append(self.path)
                path = self.path.split("?", 1)[0]
                if path == "/token":
                    assert "scope=repository" in self.path
                    return self._send(200, json.dumps({"token": TOKEN}).encode())
                if path.startswith("/cdn/"):
                    if "Python-urllib" in (self.headers.get("User-Agent") or ""):
                        return self._send(403, b"blocked user agent")  # like 1ms.run's CDN
                    if self.headers.get("Authorization"):
                        reg.cdn_auth_leaks += 1
                        return self._send(400, b"only one auth mechanism allowed")
                    digest = path.rsplit("/", 1)[1]
                    body = reg.blobs[digest]
                    if digest in reg.corrupt:
                        body = body[:-1] + bytes([body[-1] ^ 1])
                    return self._send(200, body)
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    realm = f"http://{reg.host}/token"
                    challenge = (
                        f'Bearer realm="{realm}",service="fake",scope="repository:{REPO}:pull"'
                    )
                    return self._send(401, b"{}", {"WWW-Authenticate": challenge})
                prefix = f"/v2/{REPO}/"
                if not path.startswith(prefix):
                    return self._send(404)
                kind, _, ref = path[len(prefix) :].partition("/")
                if kind == "manifests":
                    if ref == "1":
                        return self._send(200, reg.index, {"Content-Type": oci.MT_OCI_INDEX})
                    if ref in reg.manifests:
                        body = reg.manifests[ref]
                        return self._send(200, body, {"Content-Type": oci.MT_OCI_MANIFEST})
                if kind == "blobs" and ref in reg.blobs:
                    return self._send(307, b"", {"Location": f"http://{reg.host}/cdn/{ref}"})
                return self._send(404)

        return Handler

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def registry():
    with FakeRegistry() as reg:
        yield reg


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------- references


@pytest.mark.parametrize(
    ("ref", "registry", "repo", "tag", "digest"),
    [
        ("python:3.12-slim", "docker.io", "library/python", "3.12-slim", None),
        ("ubuntu", "docker.io", "library/ubuntu", "latest", None),
        ("user/repo:1", "docker.io", "user/repo", "1", None),
        ("ghcr.io/org/img:tag", "ghcr.io", "org/img", "tag", None),
        ("localhost:5000/x", "localhost:5000", "x", "latest", None),
        (
            "registry.example.com/repo:tag@sha256:" + "a" * 64,
            "registry.example.com",
            "repo",
            "tag",
            "sha256:" + "a" * 64,
        ),
        ("index.docker.io/library/python@sha256:" + "b" * 64, "docker.io", "library/python",
         None, "sha256:" + "b" * 64),
    ],
)  # fmt: skip
def test_parse_reference(ref, registry, repo, tag, digest):
    r = oci.parse_reference(ref)
    assert (r.registry, r.repository, r.tag, r.digest) == (registry, repo, tag, digest)


@pytest.mark.parametrize("ref", ["", "a b", "Py:1", "x@sha256:short", "a/../b:1"])
def test_parse_reference_rejects(ref):
    with pytest.raises(oci.OciError):
        oci.parse_reference(ref)


def test_endpoints_mirrors_then_upstream(monkeypatch):
    monkeypatch.delenv(oci.MIRRORS_ENV, raising=False)
    eps = oci.endpoints_for(oci.parse_reference("python:3.12-slim"))
    assert [e.base_url for e in eps] == [
        "https://docker.1ms.run",
        "https://docker.xuanyuan.me",
        "https://m.daocloud.io",
        "https://registry-1.docker.io",
    ]
    assert eps[2].repo(oci.parse_reference("python")) == "docker.io/library/python"
    monkeypatch.setenv(oci.MIRRORS_ENV, "")
    assert len(oci.endpoints_for(oci.parse_reference("python"))) == 1
    monkeypatch.delenv(oci.MIRRORS_ENV)
    gh = oci.endpoints_for(oci.parse_reference("ghcr.io/o/i:1"))
    assert [(e.base_url, e.prefix) for e in gh] == [
        ("https://m.daocloud.io", "ghcr.io"),
        ("https://ghcr.io", ""),
    ]


def test_parse_www_authenticate():
    scheme, params = oci.parse_www_authenticate(
        'Bearer realm="https://auth.docker.io/token",service="registry.docker.io",'
        'scope="repository:library/python:pull"'
    )
    assert scheme == "bearer"
    assert params == {
        "realm": "https://auth.docker.io/token",
        "service": "registry.docker.io",
        "scope": "repository:library/python:pull",
    }


# --------------------------------------------------------------------------- pull


def test_pull_auth_index_whiteouts_and_cache_hit(registry, tmp_path):
    ref = f"{registry.host}/{REPO}:1"
    img = oci.pull_image(ref, tmp_path, mirrors=[])
    assert not img.cached
    assert img.digest == _sha(registry.manifest)  # linux/amd64 picked, not arm64
    assert img.meta["index_digest"] == _sha(registry.index)
    assert img.path == tmp_path / "oci" / img.digest.split(":")[1]
    assert img.meta["registry_endpoint"] == registry.host
    assert any(p.startswith("/token") for p in registry.requests)
    assert registry.cdn_auth_leaks == 0  # bearer token not forwarded across the redirect
    assert img.env()["LANG"] == "C.UTF-8"
    assert img.command == ["python3"] and img.workdir == "/work"

    root = img.rootfs
    assert not (root / "etc/remove-me").exists()  # .wh.remove-me
    assert (root / "etc/added").read_bytes() == b"new"
    assert sorted(os.listdir(root / "data")) == ["new.txt"]  # opaque: old.txt + sub gone
    assert (root / "usr/bin/via-symlink").is_file()  # written through bin -> usr/bin
    assert os.readlink(root / "bin") == "usr/bin"
    assert (root / "usr/bin/tool2").read_bytes() == (root / "usr/bin/tool").read_bytes()
    assert not (root / "dev/null").exists()
    assert img.meta["unpack"]["skipped_devices"] == 1
    assert img.meta["unpack"]["whiteouts"] == 1 and img.meta["unpack"]["opaque_dirs"] == 1
    # Readability normalised for an unprivileged sandbox uid; shadow kept private.
    assert stat.S_IMODE((root / "usr/bin/tool").stat().st_mode) == 0o755
    assert stat.S_IMODE((root / "usr/share").stat().st_mode) == 0o755
    assert stat.S_IMODE((root / "usr/share/private.txt").stat().st_mode) == 0o644
    assert stat.S_IMODE((root / "etc/shadow").stat().st_mode) == 0o640
    assert not [p for p in (tmp_path / "oci").iterdir() if p.name.startswith(".tmp")]

    seen = len(registry.requests)
    again = oci.pull_image(ref, tmp_path, mirrors=[])
    assert again.cached and again.digest == img.digest
    assert again.elapsed_s < 0.1
    assert len(registry.requests) == seen  # zero HTTP for a cache hit

    by_digest = oci.pull_image(f"{registry.host}/{REPO}@{img.digest}", tmp_path, mirrors=[])
    assert by_digest.cached and len(registry.requests) == seen


def test_mirror_fallback(registry, tmp_path, monkeypatch):
    monkeypatch.delenv(oci.MIRRORS_ENV, raising=False)
    dead = f"http://127.0.0.1:{_dead_port()}"
    logs: list[str] = []
    img = oci.pull_image(
        f"{registry.host}/{REPO}:1", tmp_path, mirrors=[dead, f"http://{registry.host}"],
        timeout=5, log=logs.append,
    )  # fmt: skip
    assert img.meta["registry_endpoint"] == registry.host
    assert any(dead.split("//")[1] in line for line in logs)


def test_layer_digest_mismatch_rejected(registry, tmp_path):
    registry.corrupt.add(_sha(LAYER2))
    with pytest.raises(oci.DigestMismatch):
        oci.pull_image(f"{registry.host}/{REPO}:1", tmp_path, mirrors=[])
    oci_dir = tmp_path / "oci"
    leftovers = [p.name for p in oci_dir.iterdir() if p.name != "refs"]
    assert leftovers == []  # tmp dir removed, nothing at the final path


def test_platform_missing(registry, tmp_path):
    with pytest.raises(oci.OciError, match="linux/s390x"):
        oci.pull_image(f"{registry.host}/{REPO}:1", tmp_path, mirrors=[], platform="linux/s390x")


# --------------------------------------------------------------------------- extraction safety


def _layer_file(tmp_path: Path, entries: list[tuple], name: str = "layer") -> Path:
    path = tmp_path / name
    path.write_bytes(_tar(entries))
    return path


def test_dotdot_member_rejected(tmp_path):
    layer = _layer_file(tmp_path, [("../evil", "file", b"x", 0o644)])
    with pytest.raises(oci.UnsafePath):
        oci.unpack_layers([layer], tmp_path / "rootfs")
    assert not (tmp_path / "evil").exists()


def test_symlink_escape_clamped(tmp_path):
    outside = tmp_path / "outside"
    layer = _layer_file(
        tmp_path,
        [
            ("abs", "sym", str(outside), 0o777),
            ("rel", "sym", "../../../../outside", 0o777),
            ("abs/pwned", "file", b"x", 0o644),
            ("rel/pwned2", "file", b"x", 0o644),
            ("etc", "dir", None, 0o755),
            ("etc/.wh.x", "file", b"", 0o644),
        ],
    )
    root = tmp_path / "rootfs"
    oci.unpack_layers([layer], root)
    assert not outside.exists()
    assert (root / str(outside).lstrip("/") / "pwned").is_file()  # re-rooted absolute target
    assert (root / "outside/pwned2").is_file()  # `..` clamped at the rootfs


def test_hardlink_traversal_rejected(tmp_path):
    layer = _layer_file(tmp_path, [("x", "lnk", "../../etc/passwd", 0o644)])
    with pytest.raises(oci.UnsafePath):
        oci.unpack_layers([layer], tmp_path / "rootfs")


def test_whiteout_cannot_escape(tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep")
    layer = _layer_file(tmp_path, [("up", "sym", "/..", 0o777), ("up/.wh.victim", "file", b"", 0)])
    oci.unpack_layers([layer], tmp_path / "rootfs")
    assert victim.read_text() == "keep"


# --------------------------------------------------------------------------- bwrap argv


def _rootfs(tmp_path: Path) -> Path:
    root = tmp_path / "rootfs"
    for d in ("usr/bin", "etc", "opt/existing", "tmp", "proc", "dev", "run"):
        (root / d).mkdir(parents=True)
    (root / "etc/os-release").write_text("ID=debian\n")
    (root / "bin").symlink_to("usr/bin")
    return root


def test_bwrap_argv_simple(tmp_path):
    root = _rootfs(tmp_path)
    argv = oci.build_oci_bwrap_argv(
        root, ["python3", "-c", "1"], bind_gpu_devs=["/dev/nvidia0", "/dev/nvidiactl"],
        extra_ro_binds=[("/host/code", "/opt/existing")], env={"FOO": "bar"},
    )  # fmt: skip
    assert argv[:4] == ["setpriv", "--reuid=62900", "--regid=62900", "--clear-groups"]
    i = argv.index("bwrap")
    assert argv[i : i + 6] == ["bwrap", "--unshare-user", "--uid", "62900", "--gid", "62900"]
    assert "--unshare-net" in argv
    j = argv.index("--ro-bind")
    assert argv[j : j + 3] == ["--ro-bind", str(root), "/"]
    for seq in (
        ["--dev", "/dev"],
        ["--bind", "/proc", "/proc"],
        ["--tmpfs", "/tmp"],
        ["--tmpfs", "/run"],
        ["--dev-bind", "/dev/nvidia0", "/dev/nvidia0"],
        ["--ro-bind", "/host/code", "/opt/existing"],
        ["--setenv", "FOO", "bar"],
        ["--setenv", "HOME", "/tmp"],
    ):
        assert any(argv[k : k + len(seq)] == seq for k in range(len(argv))), seq
    assert "--remount-ro" not in argv
    assert not any(argv[k : k + 2] == ["--tmpfs", "/"] for k in range(len(argv)))
    assert argv[-4:] == ["--", "python3", "-c", "1"]


def test_bwrap_argv_missing_target_expands_root(tmp_path):
    root = _rootfs(tmp_path)
    argv = oci.build_oci_bwrap_argv(
        root, ["true"], uid=1234, unshare_net=False, setpriv=None,
        extra_ro_binds=[("/host/code", "/opt/chamber")],
    )  # fmt: skip
    assert argv[0] == "bwrap" and "--unshare-net" not in argv
    assert "--uid" in argv and argv[argv.index("--uid") + 1] == "1234"
    joined = " ".join(argv)
    assert "--tmpfs / " in joined
    assert f"--ro-bind {root}/usr /usr" in joined
    assert "--symlink usr/bin /bin" in joined
    assert "--dir /opt" in joined  # ancestor of the missing target: rebuilt on tmpfs
    assert f"--ro-bind {root}/opt/existing /opt/existing" in joined
    assert "--ro-bind /host/code /opt/chamber" in joined
    assert argv.index("--remount-ro") > argv.index("/opt/chamber")


def test_bwrap_argv_validation(tmp_path):
    root = _rootfs(tmp_path)
    with pytest.raises(ValueError):
        oci.build_oci_bwrap_argv(root, [])
    with pytest.raises(ValueError):
        oci.build_oci_bwrap_argv(root, ["true"], extra_ro_binds=[("/a", "rel")])


def test_bwrap_argv_bind_source(tmp_path):
    root = _rootfs(tmp_path)
    stage = "/opt/stage/rootfs"
    simple = oci.build_oci_bwrap_argv(root, ["true"], bind_source=Path(stage))
    j = simple.index("--ro-bind")
    assert simple[j : j + 3] == ["--ro-bind", stage, "/"]
    expanded = " ".join(
        oci.build_oci_bwrap_argv(
            root, ["true"], bind_source=Path(stage), extra_ro_binds=[("/c", "/opt/chamber")]
        )
    )
    assert f"--ro-bind {stage}/usr /usr" in expanded
    assert f"--ro-bind {stage}/opt/existing /opt/existing" in expanded
    assert str(root) not in expanded


def test_bwrap_argv_rw_binds(tmp_path):
    root = _rootfs(tmp_path)
    argv = oci.build_oci_bwrap_argv(
        root, ["true"], extra_rw_binds=[("/usr/local/vgpu", "/usr/local/vgpu")]
    )
    joined = " ".join(argv)
    assert "--bind /usr/local/vgpu /usr/local/vgpu" in joined
    assert "--dir /usr" in joined and "--remount-ro /" in joined  # missing target -> tmpfs root
