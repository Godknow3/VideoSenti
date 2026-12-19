"""Read a split ZIP without allocating a second joined archive."""
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import zipfile


class Parts(io.RawIOBase):
    def __init__(self, paths):
        self.files = [p.open('rb') for p in paths]
        self.sizes = [p.stat().st_size for p in paths]
        self.pos = 0

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.pos, sum(self.sizes))[whence] + offset
        if pos < 0:
            raise OSError("Negative seek")
        self.pos = pos
        return pos

    def readinto(self, b):
        offset = self.pos
        for f, size in zip(self.files, self.sizes):
            if offset < size:
                f.seek(offset)
                n = f.readinto(b)
                self.pos += n
                return n
            offset -= size
        return 0

    def close(self):
        for f in self.files:
            f.close()
        super().close()


def _valid_local_header(stream, offset, zinfo, total_size):
    if offset < 0 or offset + 30 > total_size:
        return False
    stream.seek(offset)
    hdr = stream.read(30)
    if len(hdr) != 30 or hdr[:4] != b"PK\x03\x04":
        return False
    flags = struct.unpack("<H", hdr[6:8])[0]
    fname_len = struct.unpack("<H", hdr[26:28])[0]
    fname = stream.read(fname_len)
    encoding = "utf-8" if (flags & 0x800) else "cp437"
    return fname.decode(encoding, errors="replace") == zinfo.orig_filename


def _repair_wrapped_offsets(z, stream, total_size):
    """Recover true local-header offsets by walking local headers sequentially.

    macOS archivers write >4 GiB archives without ZIP64 records, so central-directory
    offsets wrap at 2**32 and zipfile adds a single global correction. Walking the
    local headers from byte 0 with the central-directory compressed sizes rebuilds the
    real 64-bit offsets, including entries followed by data descriptors (flag bit 3).
    """
    if not z.filelist or total_size <= (1 << 32):
        return
    # A matching ZIP64 archive already contains absolute 64-bit offsets.
    # Let zipfile validate headers, overlap and CRC instead of walking 27 GB.
    first = min(z.filelist, key=lambda item: item.header_offset)
    if first.header_offset == 0 and _valid_local_header(stream, 0, first, total_size):
        print("Using native ZIP64 offsets", flush=True)
        return
    by_name = {}
    for zinfo in z.filelist:
        by_name.setdefault(zinfo.orig_filename, []).append(zinfo)
    limit = getattr(z, "start_dir", total_size)
    pos, found = 0, 0
    sigs = (b"PK\x03\x04", b"PK\x01\x02", b"PK\x06\x06", b"PK\x05\x06")
    while pos + 30 <= limit:
        stream.seek(pos)
        hdr = stream.read(30)
        if len(hdr) != 30 or hdr[:4] != b"PK\x03\x04":
            break
        flags = struct.unpack("<H", hdr[6:8])[0]
        fname_len, extra_len = struct.unpack("<HH", hdr[26:30])
        raw_name = stream.read(fname_len)
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        queue = by_name.get(name)
        if not queue:
            raise zipfile.BadZipFile(f"Local header {name!r} at {pos} missing from central directory")
        zinfo = queue.pop(0)
        zinfo.header_offset = pos
        if hasattr(zinfo, "_end_offset"):
            zinfo._end_offset = None
        found += 1
        pos += 30 + fname_len + extra_len + zinfo.compress_size
        if flags & 0x08:
            stream.seek(pos)
            probe = stream.read(32)
            for skip in ((16, 24, 12, 20) if probe[:4] == b"PK\x07\x08" else (12, 20)):
                if probe[skip:skip + 4] in sigs or pos + skip >= limit:
                    pos += skip
                    break
            else:
                raise zipfile.BadZipFile(f"Cannot locate data descriptor end after {name!r}")
    if found != len(z.filelist):
        raise zipfile.BadZipFile(f"Recovered {found} of {len(z.filelist)} local headers")
    print("Recovered 64-bit local header offsets for", found, "entries", flush=True)


def extract(paths, root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    parts = Parts(paths)
    total_size = sum(parts.sizes)
    with io.BufferedReader(parts, buffer_size=8 << 20) as stream, zipfile.ZipFile(stream) as z:
        _repair_wrapped_offsets(z, stream, total_size)
        entries = sorted(z.infolist(), key=lambda e: e.header_offset)
        roots = sorted({
            e.filename[:e.filename.index('features/')]
            for e in entries
            if 'features/' in e.filename and '__MACOSX' not in e.filename
        } | {
            e.filename[:-len('split_train.txt')]
            for e in entries
            if PurePosixPath(e.filename).name == 'split_train.txt' and '__MACOSX' not in e.filename
        })
        if len(roots) != 1:
            raise ValueError(f"Expected one VideoSenti layout, got {roots}. Example: {z.namelist()[:10]}")
        selected = []
        for e in entries:
            if e.is_dir() or not e.filename.startswith(roots[0]):
                continue
            rel = PurePosixPath(e.filename[len(roots[0]):].replace('\\', '/'))
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(rel)
            is_meta = str(rel) in {'fps_dict.json','gt.json','point_label.csv','split_train.txt','split_test.txt'}
            is_feat = (
                len(rel.parts) == 4
                and rel.parts[0] == 'features'
                and rel.parts[1] in {'train', 'test'}
                and rel.parts[2] in {'rgb', 'logmfcc', 'img'}
                and rel.suffix == '.npy'
                and not rel.name.startswith('._')
            )
            if not (is_meta or is_feat):
                continue
            dest = (root / rel).resolve()
            if root not in dest.parents:
                raise ValueError(dest)
            selected.append((e, dest))
        if not selected:
            raise ValueError("No RGB, logmfcc or face files selected")
        need = sum(e.file_size for e,p in selected if not p.exists())
        print('Extracting', len(selected), 'files, additional GB', need/1e9, flush=True)
        if need > shutil.disk_usage(root).free:
            raise OSError('Insufficient runtime space')
        for i,(e,p) in enumerate(selected):
            if p.exists():
                import zlib
                with p.open('rb') as f:
                    crc = 0
                    for buf in iter(lambda:f.read(1<<20), b''):
                        crc = zlib.crc32(buf, crc)
                if crc != e.CRC or p.stat().st_size != e.file_size:
                    raise ValueError(f"Conflicting existing file {p}")
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            if total_size > (1 << 32) and not _valid_local_header(stream, e.header_offset, e, total_size):
                raise zipfile.BadZipFile(f"Invalid local header offset {e.header_offset} for {e.filename}")
            tmp = p.with_suffix(p.suffix+'.extracting')
            with z.open(e) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, p)
            if i % 200 == 0:
                print(i, p.name, flush=True)
    return root
