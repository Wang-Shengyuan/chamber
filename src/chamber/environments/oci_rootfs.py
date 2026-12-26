"""Daemonless OCI/Docker image pull + rootless unpack into a cached rootfs, plus bwrap argv.

Standard library only, and no Chamber imports: the file is also copied verbatim into
remote hosts (e.g. BLSC ACKCS containers) and run there with the system `python3`.

    img = pull_image("python:3.12-slim", cache_root=Path("/root/shared-nvme/chamber-cache"))
    argv = build_oci_bwrap_argv(img.rootfs, ["python3", "-c", "print(1)"], env=img.env())

Layout under `<cache_root>/oci/`:

    <sha256 hex of the platform manifest>/rootfs/      unpacked layers (read-only use)
    <sha256 hex>/config.json                           the image config blob
    <sha256 hex>/meta.json                             reference, digests, registry, timings
    refs/<ref key>.json                                tag -> digest (cache hit with no network)

A pull writes into `.tmp-*` and is renamed into place only when complete, so a crashed
or concurrent pull never leaves a half-unpacked rootfs at the final path.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DOCKER_HUB = "docker.io"
DOCKER_HUB_API = "registry-1.docker.io"
# Docker Hub pull-through mirrors reachable from mainland China, tried in order before the
# upstream registry. An entry may carry a path prefix (`host/prefix`): `m.daocloud.io`
# serves `docker.io/library/python` as repository `docker.io/library/python`.
DEFAULT_HUB_MIRRORS: tuple[str, ...] = (
    "docker.1ms.run",
    "docker.xuanyuan.me",
    "m.daocloud.io/docker.io",
)
MIRRORS_ENV = "CHAMBER_OCI_MIRRORS"  # comma-separated; "" = upstream only
# Mirror CDNs (e.g. docker.1ms.run's CloudFront) answer 403 to urllib's `Python-urllib/x.y`.
USER_AGENT = "chamber-oci/0.1"

MT_OCI_INDEX = "application/vnd.oci.image.index.v1+json"
MT_DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
MT_OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
MT_DOCKER_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
INDEX_TYPES = frozenset({MT_OCI_INDEX, MT_DOCKER_LIST})
MANIFEST_TYPES = frozenset({MT_OCI_MANIFEST, MT_DOCKER_MANIFEST})
ACCEPT = ", ".join([MT_OCI_INDEX, MT_DOCKER_LIST, MT_OCI_MANIFEST, MT_DOCKER_MANIFEST])

WHITEOUT_PREFIX = ".wh."
WHITEOUT_OPAQUE = ".wh..wh..opq"
DEFAULT_UID = 62900
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Never made world-readable by the readability pass, even under a system dir.
_PRIVATE_NAMES = frozenset({"shadow", "shadow-", "gshadow", "gshadow-"})
_READABLE_TOP = ("usr", "lib", "lib32", "lib64", "libx32", "bin", "sbin", "etc", "opt")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_CHUNK = 1 << 20


class OciError(RuntimeError):
    pass


class DigestMismatch(OciError):
    pass


class UnsafePath(OciError):
    pass


# --------------------------------------------------------------------------- references


@dataclass(frozen=True)
class ImageRef:
    registry: str  # canonical name: "docker.io", "ghcr.io", "localhost:5000"
    repository: str  # "library/python"
    tag: str | None = None
    digest: str | None = None

    @property
    def reference(self) -> str:
        """What goes after `/manifests/`: the digest when pinned, else the tag."""
        return self.digest or self.tag or "latest"

    def __str__(self) -> str:
        out = f"{self.registry}/{self.repository}"
        if self.tag:
            out += f":{self.tag}"
        if self.digest:
            out += f"@{self.digest}"
        return out


def parse_reference(ref: str) -> ImageRef:
    """`python:3.12-slim` -> docker.io/library/python:3.12-slim; `host/repo:tag@sha256:...`."""
    text = ref.strip()
    if not text or any(c.isspace() for c in text):
        raise OciError(f"invalid image reference {ref!r}")
    digest = None
    if "@" in text:
        text, digest = text.split("@", 1)
        if not _DIGEST_RE.match(digest):
            raise OciError(f"unsupported digest in {ref!r} (want sha256:<64 hex>)")
    first, _, rest = text.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        registry, remainder = first, rest
    else:
        registry, remainder = DOCKER_HUB, text
    if registry in ("index.docker.io", "registry-1.docker.io"):
        registry = DOCKER_HUB
    tag = None
    last = remainder.rsplit("/", 1)[-1]
    if ":" in last:
        remainder, tag = remainder.rsplit(":", 1)
    if not tag and not digest:
        tag = "latest"
    if registry == DOCKER_HUB and "/" not in remainder:
        remainder = f"library/{remainder}"
    if not re.fullmatch(r"[a-z0-9]+(?:(?:[._]|__|-+|/)[a-z0-9]+)*", remainder):
        raise OciError(f"invalid repository {remainder!r} in {ref!r}")
    if tag is not None and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag):
        raise OciError(f"invalid tag {tag!r} in {ref!r}")
    return ImageRef(registry, remainder, tag, digest)


@dataclass(frozen=True)
class Endpoint:
    """One place to pull from: a mirror (`host[/prefix]`) or the upstream registry."""

    base_url: str  # "https://docker.1ms.run"
    prefix: str = ""  # repository prefix on prefix-style mirrors ("docker.io")
    name: str = ""

    def repo(self, ref: ImageRef) -> str:
        return f"{self.prefix}/{ref.repository}" if self.prefix else ref.repository


def _endpoint(spec: str) -> Endpoint:
    spec = spec.strip().rstrip("/")
    scheme = "https"
    if "://" in spec:
        scheme, spec = spec.split("://", 1)
    host, _, prefix = spec.partition("/")
    return Endpoint(f"{scheme}://{host}", prefix.strip("/"), name=spec)


def endpoints_for(ref: ImageRef, mirrors: Sequence[str] | None = None) -> list[Endpoint]:
    """Mirrors first, then the upstream registry. `mirrors=None` -> env or the defaults."""
    if mirrors is None:
        env = os.environ.get(MIRRORS_ENV)
        if env is not None:
            mirrors = [m for m in env.split(",") if m.strip()]
        elif ref.registry == DOCKER_HUB:
            mirrors = DEFAULT_HUB_MIRRORS
        else:
            mirrors = (f"m.daocloud.io/{ref.registry}",)
    out = [_endpoint(m) for m in mirrors]
    if ref.registry == DOCKER_HUB:
        upstream = Endpoint(f"https://{DOCKER_HUB_API}", name=DOCKER_HUB_API)
    elif ref.registry.startswith(("localhost", "127.0.0.1")):
        upstream = Endpoint(f"http://{ref.registry}", name=ref.registry)
    else:
        upstream = Endpoint(f"https://{ref.registry}", name=ref.registry)
    if upstream.base_url not in {e.base_url for e in out if not e.prefix}:
        out.append(upstream)
    return out


# --------------------------------------------------------------------------- registry client


def parse_www_authenticate(header: str) -> tuple[str, dict[str, str]]:
    """`Bearer realm="...",service="...",scope="..."` -> ("bearer", {...})."""
    scheme, _, rest = header.strip().partition(" ")
    params = {
        m.group(1).lower(): m.group(2) if m.group(2) is not None else m.group(3)
        for m in re.finditer(r'(\w+)=(?:"([^"]*)"|([^\s,]+))', rest)
    }
    return scheme.lower(), params


class RegistryClient:
    """Anonymous OCI Distribution v2 client for one endpoint (bearer tokens cached)."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        timeout: float = 60.0,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout = timeout
        self.opener = opener or urllib.request.build_opener()
        self._tokens: dict[str, str] = {}
        self.requests = 0

    def _token(self, challenge: str, repo: str) -> str | None:
        scheme, params = parse_www_authenticate(challenge)
        if scheme != "bearer" or "realm" not in params:
            return None
        scope = params.get("scope") or f"repository:{repo}:pull"
        if scope in self._tokens:
            return self._tokens[scope]
        query = {"scope": scope}
        if params.get("service"):
            query["service"] = params["service"]
        url = params["realm"] + ("&" if "?" in params["realm"] else "?")
        url += urllib.parse.urlencode(query)
        self.requests += 1
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with self.opener.open(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        token = body.get("token") or body.get("access_token")
        if not token:
            raise OciError(f"token endpoint {params['realm']} returned no token")
        self._tokens[scope] = token
        return token

    def get(self, path: str, repo: str, accept: str | None = None):
        """GET `/v2/<path>`; answers one bearer challenge. Caller closes the response."""
        url = f"{self.endpoint.base_url}/v2/{path}"
        token = next(iter(self._tokens.values()), None) if self._tokens else None
        for attempt in range(2):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            if accept:
                req.add_header("Accept", accept)
            if token:
                # Unredirected: blob redirects go to a CDN / object store with its own auth.
                req.add_unredirected_header("Authorization", f"Bearer {token}")
            self.requests += 1
            try:
                return self.opener.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                challenge = exc.headers.get("WWW-Authenticate", "") if exc.headers else ""
                if exc.code == 401 and attempt == 0 and challenge:
                    exc.close()
                    token = self._token(challenge, repo)
                    if token:
                        continue
                raise
        raise OciError(f"unauthorized: {url}")  # pragma: no cover

    def manifest(self, ref: ImageRef, reference: str) -> tuple[dict[str, Any], str, str]:
        """(manifest json, media type, sha256 digest of the exact bytes)."""
        repo = self.endpoint.repo(ref)
        with self.get(f"{repo}/manifests/{reference}", repo, accept=ACCEPT) as resp:
            body = resp.read()
            ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        if reference.startswith("sha256:") and digest != reference:
            raise DigestMismatch(f"manifest {reference} has digest {digest}")
        data = json.loads(body.decode("utf-8"))
        media = data.get("mediaType") or ctype
        if not media:
            media = MT_OCI_INDEX if "manifests" in data else MT_OCI_MANIFEST
        return data, media, digest

    def blob_to(self, ref: ImageRef, digest: str, dest: Path, size: int | None = None) -> int:
        """Stream a blob to `dest`, verifying sha256 (and size); returns the byte count."""
        if not _DIGEST_RE.match(digest):
            raise OciError(f"unsupported blob digest {digest!r}")
        repo = self.endpoint.repo(ref)
        h = hashlib.sha256()
        n = 0
        tmp = dest.with_name(dest.name + ".part")
        try:
            with self.get(f"{repo}/blobs/{digest}", repo) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(_CHUNK):
                    h.update(chunk)
                    fh.write(chunk)
                    n += len(chunk)
            got = "sha256:" + h.hexdigest()
            if got != digest:
                raise DigestMismatch(f"blob {digest} downloaded as {got} ({n} bytes)")
            if size is not None and n != size:
                raise DigestMismatch(f"blob {digest} is {n} bytes, manifest says {size}")
            os.replace(tmp, dest)
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        return n


# --------------------------------------------------------------------------- safe extraction


def _clean_member_name(name: str) -> PurePosixPath | None:
    """Tar member name -> path relative to the rootfs; None for the root itself."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise UnsafePath(f"layer entry escapes the rootfs: {name!r}")
    return PurePosixPath(*parts) if parts else None


def secure_join(root: Path, rel: PurePosixPath | str, *, follow_last: bool = False) -> Path:
    """Resolve `rel` under `root` as if `root` were `/` (chroot-style symlink resolution).

    Symlinks in intermediate components (absolute or relative, e.g. Debian's merged-/usr
    `bin -> usr/bin`) are followed but clamped at `root`, so nothing a layer contains can
    make extraction write outside the rootfs.
    """
    root = Path(root)
    todo = [p for p in PurePosixPath(rel).parts if p not in ("/", "", ".")]
    done: list[str] = []
    hops = 0
    while todo:
        part = todo.pop(0)
        if part == "..":
            if done:
                done.pop()
            continue
        candidate = root.joinpath(*done, part)
        last = not todo
        if (follow_last or not last) and candidate.is_symlink():
            hops += 1
            if hops > 64:
                raise UnsafePath(f"too many symlinks resolving {rel!s}")
            target = os.readlink(candidate)
            if target.startswith("/"):
                done = []
            todo = [p for p in PurePosixPath(target).parts if p not in ("/", "", ".")] + todo
            continue
        done.append(part)
    return root.joinpath(*done)


def _rm(path: Path) -> None:
    if path.is_symlink() or not path.exists():
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        return
    if path.is_dir():
        _rmtree(path)
    else:
        path.unlink()


def _rmtree(path: Path) -> None:
    def onexc(func: Callable, p: str, exc: BaseException) -> None:
        # Read-only dirs from a layer (0555) block their own cleanup when not root.
        with contextlib.suppress(OSError):
            os.chmod(os.path.dirname(p), 0o700)
            if os.path.isdir(p) and not os.path.islink(p):
                os.chmod(p, 0o700)
        func(p)

    shutil.rmtree(path, onexc=onexc)  # type: ignore[call-arg]


@dataclass
class UnpackStats:
    files: int = 0
    dirs: int = 0
    symlinks: int = 0
    hardlinks: int = 0
    whiteouts: int = 0
    opaque_dirs: int = 0
    skipped_devices: int = 0
    chown_failures: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class _Unpacker:
    rootfs: Path
    stats: UnpackStats = field(default_factory=UnpackStats)
    dir_modes: dict[str, int] = field(default_factory=dict)
    is_root: bool = field(default_factory=lambda: hasattr(os, "geteuid") and os.geteuid() == 0)

    def _parent_dir(self, rel: PurePosixPath) -> Path:
        parent = secure_join(self.rootfs, rel.parent, follow_last=True)
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            _rm(parent)
        parent.mkdir(parents=True, exist_ok=True)
        return parent

    def _chown(self, path: Path, info: tarfile.TarInfo) -> None:
        if not self.is_root:
            return
        try:
            os.lchown(path, info.uid, info.gid)
        except OSError:
            self.stats.chown_failures += 1

    def apply_layer(self, layer: Path) -> None:
        added: set[str] = set()
        opaque: list[PurePosixPath] = []
        with tarfile.open(layer, "r:*") as tar:
            for info in tar:
                rel = _clean_member_name(info.name)
                if rel is None:
                    continue
                name = rel.name
                if name == WHITEOUT_OPAQUE:
                    opaque.append(rel.parent)
                    self.stats.opaque_dirs += 1
                    continue
                if name.startswith(WHITEOUT_PREFIX):
                    target = rel.parent / name[len(WHITEOUT_PREFIX) :]
                    victim = secure_join(self.rootfs, target)
                    if victim.exists() or victim.is_symlink():
                        _rm(victim)
                    self.stats.whiteouts += 1
                    continue
                added.add(str(rel))
                added.update(str(a) for a in rel.parents if a.parts)
                self._extract(tar, info, rel)
        # Opaque dirs hide every lower-layer child; entries this layer added stay.
        for d in opaque:
            base = secure_join(self.rootfs, d, follow_last=True)
            if not base.is_dir():
                continue
            for child in list(base.iterdir()):
                rel_child = str(d / child.name) if d.parts else child.name
                if rel_child not in added:
                    _rm(child)

    def _extract(self, tar: tarfile.TarFile, info: tarfile.TarInfo, rel: PurePosixPath) -> None:
        parent = self._parent_dir(rel)
        dest = parent / rel.name
        mode = info.mode & 0o1777  # setuid/setgid dropped: meaningless (nosuid) in the sandbox
        if info.isdir():
            if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
                _rm(dest)
            dest.mkdir(exist_ok=True)
            os.chmod(dest, 0o700 | mode)  # Owner-writable until finalize(), for later layers.
            self.dir_modes[str(dest)] = mode
            self._chown(dest, info)
            self.stats.dirs += 1
            return
        if dest.is_symlink() or dest.exists():
            _rm(dest)
        if info.issym():
            os.symlink(info.linkname, dest)
            self._chown(dest, info)
            self.stats.symlinks += 1
        elif info.islnk():
            link_rel = _clean_member_name(info.linkname)
            if link_rel is None:
                raise UnsafePath(f"hard link to the rootfs itself: {info.name!r}")
            src = secure_join(self.rootfs, link_rel)
            if src.is_symlink():
                os.symlink(os.readlink(src), dest)
            elif src.is_file():
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copy2(src, dest)
            else:
                raise OciError(f"hard link {info.name!r} -> missing {info.linkname!r}")
            self.stats.hardlinks += 1
        elif info.isfile():
            src_fh = tar.extractfile(info)
            assert src_fh is not None
            with src_fh, open(dest, "wb") as out:
                shutil.copyfileobj(src_fh, out, _CHUNK)
            self._chown(dest, info)
            os.chmod(dest, mode)
            with contextlib.suppress(OSError):
                os.utime(dest, (info.mtime, info.mtime))
            self.stats.files += 1
        else:  # char/block devices, FIFOs: not creatable rootless; bwrap gives a fresh /dev
            self.stats.skipped_devices += 1

    def finalize(self, *, readable: bool = True) -> None:
        """Restore layer dir modes (deepest first); make system dirs readable by any uid."""
        for path in sorted(self.dir_modes, key=lambda p: p.count("/"), reverse=True):
            mode = self.dir_modes[path]
            with contextlib.suppress(FileNotFoundError):
                os.chmod(path, mode)
        if readable:
            normalize_readability(self.rootfs)


def normalize_readability(rootfs: Path, tops: Iterable[str] = _READABLE_TOP) -> int:
    """`a+rX` under the system dirs so an unprivileged sandbox uid can read and exec them.

    Owner-readable files gain o+r, owner-executable ones o+x, directories a+rx; shadow
    files keep their modes. Returns how many inodes changed.
    """
    changed = 0
    for top in tops:
        base = rootfs / top
        if base.is_symlink() or not base.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for name in ["", *filenames]:  # Subdirectories come round as `dirpath`.
                path = os.path.join(dirpath, name) if name else dirpath
                if name in _PRIVATE_NAMES:
                    continue
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode):
                    continue
                mode = stat.S_IMODE(st.st_mode)
                want = mode
                if stat.S_ISDIR(st.st_mode):
                    want |= 0o555
                elif stat.S_ISREG(st.st_mode):
                    if mode & 0o400:
                        want |= 0o444
                    if mode & 0o100:
                        want |= 0o111
                if want != mode:
                    os.chmod(path, want)
                    changed += 1
    return changed


def unpack_layers(layers: Sequence[Path], rootfs: Path, *, readable: bool = True) -> UnpackStats:
    """Apply layer tarballs (gzip / plain / bz2 / xz) in order with OCI whiteouts."""
    rootfs.mkdir(parents=True, exist_ok=True)
    unpacker = _Unpacker(rootfs)
    for layer in layers:
        unpacker.apply_layer(layer)
    unpacker.finalize(readable=readable)
    os.chmod(rootfs, 0o755)
    return unpacker.stats


# --------------------------------------------------------------------------- pull + cache


@dataclass
class OciImage:
    reference: str
    digest: str  # sha256 of the platform-specific image manifest (the cache key)
    path: Path
    config: dict[str, Any]
    meta: dict[str, Any]
    cached: bool
    elapsed_s: float

    @property
    def rootfs(self) -> Path:
        return self.path / "rootfs"

    @property
    def runtime(self) -> dict[str, Any]:
        return self.config.get("config") or {}

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        out: dict[str, str] = {}
        for item in self.runtime.get("Env") or []:
            key, sep, value = item.partition("=")
            if sep:
                out[key] = value
        out.setdefault("PATH", DEFAULT_PATH)
        out.update(extra or {})
        return out

    @property
    def command(self) -> list[str]:
        return list(self.runtime.get("Entrypoint") or []) + list(self.runtime.get("Cmd") or [])

    @property
    def workdir(self) -> str:
        return self.runtime.get("WorkingDir") or "/"


def _ref_key(ref: ImageRef, platform: str) -> str:
    raw = f"{ref}|{platform}"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{ref.repository}_{ref.tag or 'digest'}")[-60:]
    return f"{slug}-{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _load_cached(oci_dir: Path, digest: str, ref: str, t0: float) -> OciImage | None:
    path = oci_dir / digest.split(":", 1)[1]
    if not (path / "rootfs").is_dir() or not (path / "meta.json").is_file():
        return None
    config = json.loads((path / "config.json").read_text())
    meta = json.loads((path / "meta.json").read_text())
    return OciImage(ref, digest, path, config, meta, True, time.monotonic() - t0)


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def select_platform(index: dict[str, Any], platform: str) -> dict[str, Any]:
    """The `manifests[]` entry for `os/arch[/variant]` (attestation entries skipped)."""
    os_name, _, rest = platform.partition("/")
    arch, _, variant = rest.partition("/")
    for entry in index.get("manifests") or []:
        plat = entry.get("platform") or {}
        if plat.get("os") != os_name or plat.get("architecture") != arch:
            continue
        if variant and plat.get("variant") not in (variant, None):
            continue
        return entry
    have = sorted(
        "/".join(x for x in (p.get("os"), p.get("architecture"), p.get("variant")) if x)
        for p in (e.get("platform") or {} for e in index.get("manifests") or [])
    )
    raise OciError(f"no {platform} image in the index (have: {', '.join(have) or 'none'})")


def pull_image(
    ref: str,
    cache_root: Path,
    *,
    cache_dir: Path | None = None,
    platform: str = "linux/amd64",
    mirrors: Sequence[str] | None = None,
    refresh: bool = False,
    timeout: float = 60.0,
    opener: urllib.request.OpenerDirector | None = None,
    log: Callable[[str], None] | None = None,
) -> OciImage:
    """Pull `ref` for `platform` into `<cache_root>/oci/<digest>/` (cached; atomic)."""
    t0 = time.monotonic()
    say = log or (lambda _msg: None)
    image_ref = parse_reference(ref)
    oci_dir = Path(cache_dir) if cache_dir is not None else Path(cache_root) / "oci"
    refs_dir = oci_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_file = refs_dir / f"{_ref_key(image_ref, platform)}.json"
    if not refresh:
        if image_ref.digest:
            hit = _load_cached(oci_dir, image_ref.digest, ref, t0)
            if hit is not None:
                return hit
        if ref_file.is_file():
            known = json.loads(ref_file.read_text()).get("digest", "")
            hit = _load_cached(oci_dir, known, ref, t0) if _DIGEST_RE.match(known) else None
            if hit is not None:
                return hit

    errors: list[str] = []
    for endpoint in endpoints_for(image_ref, mirrors):
        client = RegistryClient(endpoint, timeout=timeout, opener=opener)
        try:
            image = _pull_from(client, image_ref, ref, oci_dir, platform, t0, say)
        except (urllib.error.URLError, OSError, ValueError, KeyError, OciError) as exc:
            if isinstance(exc, (DigestMismatch, UnsafePath)):
                raise
            msg = f"{endpoint.name}: {type(exc).__name__}: {exc}"
            say(f"oci: {msg}")
            errors.append(msg)
            continue
        _write_json(ref_file, {"reference": ref, "platform": platform, "digest": image.digest})
        return image
    raise OciError(f"could not pull {ref}: " + "; ".join(errors))


def _pull_from(
    client: RegistryClient,
    image_ref: ImageRef,
    ref: str,
    oci_dir: Path,
    platform: str,
    t0: float,
    say: Callable[[str], None],
) -> OciImage:
    data, media, top_digest = client.manifest(image_ref, image_ref.reference)
    index_digest = None
    if media in INDEX_TYPES or "manifests" in data:
        index_digest = top_digest
        entry = select_platform(data, platform)
        data, media, digest = client.manifest(image_ref, entry["digest"])
    else:
        digest = top_digest
    if media not in MANIFEST_TYPES and "layers" not in data:
        raise OciError(f"unsupported manifest media type {media!r}")
    hit = _load_cached(oci_dir, digest, ref, t0)
    if hit is not None:  # Tag moved to a digest already on disk (or refresh=True).
        return hit
    say(f"oci: {image_ref} -> {digest} via {client.endpoint.name}")
    hexd = digest.split(":", 1)[1]
    tmp = oci_dir / f".tmp-{hexd[:16]}-{os.getpid()}-{secrets.token_hex(4)}"
    tmp.mkdir(parents=True)
    try:
        blobs = tmp / "blobs"
        blobs.mkdir()
        t_dl = time.monotonic()
        cfg_desc = data["config"]
        cfg_path = blobs / "config"
        client.blob_to(image_ref, cfg_desc["digest"], cfg_path, cfg_desc.get("size"))
        config = json.loads(cfg_path.read_text())
        layer_paths: list[Path] = []
        layer_bytes = 0
        for i, layer in enumerate(data.get("layers") or []):
            lmedia = layer.get("mediaType", "")
            if "zstd" in lmedia:
                raise OciError(f"layer {layer['digest']} is zstd ({lmedia}); unsupported")
            if "nondistributable" in lmedia or "foreign" in lmedia:
                raise OciError(f"foreign layer {layer['digest']} not supported")
            dest = blobs / f"layer-{i:03d}"
            layer_bytes += client.blob_to(image_ref, layer["digest"], dest, layer.get("size"))
            layer_paths.append(dest)
        download_s = time.monotonic() - t_dl
        t_un = time.monotonic()
        stats = unpack_layers(layer_paths, tmp / "rootfs")
        unpack_s = time.monotonic() - t_un
        shutil.rmtree(blobs)
        meta = {
            "reference": ref,
            "canonical": str(image_ref),
            "platform": platform,
            "digest": digest,
            "index_digest": index_digest,
            "manifest_media_type": media,
            "registry_endpoint": client.endpoint.name,
            "layers": [ly["digest"] for ly in data.get("layers") or []],
            "compressed_bytes": layer_bytes,
            "download_s": round(download_s, 3),
            "unpack_s": round(unpack_s, 3),
            "http_requests": client.requests,
            "unpack": stats.as_dict(),
            "pulled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json(tmp / "config.json", config)
        _write_json(tmp / "meta.json", meta)
        final = oci_dir / hexd
        try:
            os.rename(tmp, final)
        except OSError:
            if not (final / "meta.json").is_file():
                raise
            _rmtree(tmp)  # A concurrent pull won the rename; use its copy.
            meta = json.loads((final / "meta.json").read_text())
    except BaseException:
        if tmp.exists():
            _rmtree(tmp)
        raise
    return OciImage(ref, digest, final, config, meta, False, time.monotonic() - t0)


# --------------------------------------------------------------------------- bwrap argv


def _missing(rootfs: Path, target: str) -> bool:
    rel = PurePosixPath(target).relative_to("/")
    return not (rootfs / rel).exists() and not (rootfs / rel).is_symlink()


def _expand_root(rootfs: Path, targets: Sequence[str], source: Path) -> list[str]:
    """`--tmpfs /` plus per-entry binds of `rootfs`, recursing only into target ancestors.

    Needed when a bind target does not exist in the (read-only, root-owned) rootfs: bwrap
    cannot create a mount point there, but it can on the tmpfs.
    """
    ancestors: set[PurePosixPath] = set()
    for t in targets:
        p = PurePosixPath(t)
        ancestors.update(a for a in p.parents if a != PurePosixPath("/"))
    args = ["--tmpfs", "/"]

    def walk(rel: PurePosixPath) -> None:
        host = rootfs.joinpath(*rel.parts[1:])
        for child in sorted(os.listdir(host)):
            inner = rel / child
            src = host / child
            if src.is_symlink():
                args.extend(["--symlink", os.readlink(src), str(inner)])
            elif inner in ancestors and src.is_dir():
                args.extend(["--dir", str(inner)])
                walk(inner)
            elif src.is_dir() or src.is_file():
                args.extend(["--ro-bind", str(source.joinpath(*inner.parts[1:])), str(inner)])

    walk(PurePosixPath("/"))
    return args


def build_oci_bwrap_argv(
    rootfs: Path,
    cmd: Sequence[str],
    *,
    uid: int = DEFAULT_UID,
    unshare_net: bool = True,
    bind_gpu_devs: Sequence[str] = (),
    extra_ro_binds: Sequence[tuple[str, str]] = (),
    env: dict[str, str] | None = None,
    setpriv: str | None = "setpriv",
    extra_rw_binds: Sequence[tuple[str, str]] = (),
    bwrap: str = "bwrap",
    workdir: str = "/",
    hostname: str = "chamber-oci",
    bind_source: Path | None = None,
    proc_mode: str | None = None,
) -> list[str]:
    """argv running `cmd` as `uid` inside `rootfs` (read-only `/`).

    `bind_source` is the path bwrap binds in place of `rootfs` (default: `rootfs`), e.g. a
    root-side staging mount point (`chamber/environments/bwrap/staging.py`) when the cache
    sits under a dir the sandbox uid cannot traverse, such as `/root/shared-nvme`. The
    rootfs itself is still read on the host to find missing mount points.

    `setpriv` (the *host's* binary, so the image need not ship one) drops the host uid
    before bwrap starts; bwrap's own `--unshare-user --uid/--gid` makes the process see
    the same uid inside. `setpriv=None` skips the host-side drop (when already unprivileged).
    """
    rootfs = Path(rootfs)
    source = Path(bind_source) if bind_source is not None else rootfs
    if not cmd:
        raise ValueError("cmd must not be empty")
    # GPU nodes land on bwrap's fresh /dev tmpfs; only the extra binds need mount points.
    targets = [dst for _src, dst in [*extra_ro_binds, *extra_rw_binds]]
    if proc_mode:
        targets.extend(["/var/tmp", "/tmp", "/run", "/proc", "/dev"])
    for t in targets:
        if not t.startswith("/") or ".." in PurePosixPath(t).parts:
            raise ValueError(f"bind target must be an absolute path: {t!r}")
    if any(_missing(rootfs, t) for t in targets):
        root_args = _expand_root(rootfs, targets, source)
        remount = ["--remount-ro", "/"]
    else:
        root_args = ["--ro-bind", str(source), "/"]
        remount = []
    argv: list[str] = []
    if setpriv:
        argv += [setpriv, f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    argv += [bwrap, "--unshare-user", "--uid", str(uid), "--gid", str(uid)]
    if unshare_net:
        argv.append("--unshare-net")
    argv += ["--unshare-ipc", "--unshare-uts", "--hostname", hostname]
    argv += ["--die-with-parent", "--clearenv", *root_args]
    argv += ["--dev", "/dev"]
    if proc_mode == "mount":
        argv += ["--unshare-pid", "--proc", "/proc"]
    elif proc_mode == "bind":
        # Host procfs uses host thread IDs. CUDA names its helper threads by
        # writing /proc/self/task/<tid>/comm. Expose just this process's task
        # subtree writable, keeping the rest (including other PIDs) read-only.
        argv += ["--ro-bind", "/proc", "/proc"]
        if bind_gpu_devs:
            argv += ["--bind", "/proc/self/task", "/proc/self/task"]
    elif proc_mode is None:
        argv += ["--bind", "/proc", "/proc"]
    else:
        raise ValueError(f"unknown proc mode: {proc_mode}")
    argv += ["--tmpfs", "/tmp", "--tmpfs", "/run"]
    if proc_mode:
        argv += ["--tmpfs", "/dev/shm", "--tmpfs", "/var/tmp", "--dir", "/tmp/home"]
        argv += ["--perms", "0700", "--dir", "/tmp/runtime"]
    for dev in bind_gpu_devs:
        argv += ["--dev-bind", dev, dev]
    for src, dst in extra_ro_binds:
        argv += ["--ro-bind", src, dst]
    for src, dst in extra_rw_binds:  # e.g. HAMi vGPU's shared region dir /usr/local/vgpu
        argv += ["--bind", src, dst]
    argv += remount
    full_env = {"PATH": DEFAULT_PATH, "HOME": "/tmp", **(env or {})}
    for key, value in sorted(full_env.items()):
        argv += ["--setenv", key, value]
    argv += ["--chdir", workdir, "--", *cmd]
    return argv


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Pull + unpack an OCI image (no Docker daemon)")
    p.add_argument("ref")
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--platform", default="linux/amd64")
    p.add_argument("--mirror", action="append", dest="mirrors", help="repeatable; '' = none")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args(argv)
    mirrors = [m for m in args.mirrors if m] if args.mirrors is not None else None
    img = pull_image(
        args.ref,
        args.cache_root,
        platform=args.platform,
        mirrors=mirrors,
        refresh=args.refresh,
        log=lambda m: print(m, flush=True),
    )
    out = {"digest": img.digest, "path": str(img.path), "cached": img.cached}
    print(json.dumps({**out, "elapsed_s": round(img.elapsed_s, 4), "meta": img.meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
