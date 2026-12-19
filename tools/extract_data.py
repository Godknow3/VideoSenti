"""按顺序读取 ZIP 分卷，省去合并存档占用的额外空间。"""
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
        for part, size in zip(self.files, self.sizes):
            if offset < size:
                part.seek(offset)
                bytes_read = part.readinto(b)
                self.pos += bytes_read
                return bytes_read
            offset -= size
        return 0

    def close(self):
        for part in self.files:
            part.close()
        super().close()


def _valid_local_header(stream, offset, zinfo, total_size):
    if offset < 0 or offset + 30 > total_size:
        return False
    stream.seek(offset)
    header = stream.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        return False
    flags = struct.unpack("<H", header[6:8])[0]
    name_size = struct.unpack("<H", header[26:28])[0]
    raw_name = stream.read(name_size)
    encoding = "utf-8" if (flags & 0x800) else "cp437"
    return raw_name.decode(encoding, errors="replace") == zinfo.orig_filename


def _repair_wrapped_offsets(z, stream, total_size):
    """从第一个本地文件头开始，逐项恢复真实的 64 位偏移量。

    部分 macOS 工具创建的压缩包超过 4 GiB 却缺少 ZIP64 记录，
    中央目录中的偏移量会在 2**32 处回绕，zipfile 的统一修正无法覆盖所有条目。
    这里根据中央目录记录的压缩大小定位下一个文件头。
    若标志位 3 置位，还要跳过文件数据后的描述符。
    """
    if not z.filelist or total_size <= (1 << 32):
        return
    # 首个文件头匹配时，直接使用 ZIP64 的绝对偏移量。
    # 由 zipfile 校验文件头、数据重叠和 CRC，省去全量扫描。
    first = min(z.filelist, key=lambda item: item.header_offset)
    if first.header_offset == 0 and _valid_local_header(stream, 0, first, total_size):
        print("Using native ZIP64 offsets", flush=True)
        return
    by_name = {}
    for zinfo in z.filelist:
        by_name.setdefault(zinfo.orig_filename, []).append(zinfo)
    limit = getattr(z, "start_dir", total_size)
    pos, found = 0, 0
    signatures = (b"PK\x03\x04", b"PK\x01\x02", b"PK\x06\x06", b"PK\x05\x06")
    while pos + 30 <= limit:
        stream.seek(pos)
        header = stream.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            break
        flags = struct.unpack("<H", header[6:8])[0]
        name_size, extra_size = struct.unpack("<HH", header[26:30])
        raw_name = stream.read(name_size)
        name = raw_name.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        queue = by_name.get(name)
        if not queue:
            raise zipfile.BadZipFile(f"Local header {name!r} at {pos} missing from central directory")
        zinfo = queue.pop(0)
        zinfo.header_offset = pos
        if hasattr(zinfo, "_end_offset"):
            zinfo._end_offset = None
        found += 1
        pos += 30 + name_size + extra_size + zinfo.compress_size
        if flags & 0x08:
            stream.seek(pos)
            probe = stream.read(32)
            for skip in ((16, 24, 12, 20) if probe[:4] == b"PK\x07\x08" else (12, 20)):
                if probe[skip:skip + 4] in signatures or pos + skip >= limit:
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
            entry.filename[:entry.filename.index('features/')]
            for entry in entries
            if 'features/' in entry.filename and '__MACOSX' not in entry.filename
        } | {
            entry.filename[:-len('split_train.txt')]
            for entry in entries
            if PurePosixPath(entry.filename).name == 'split_train.txt' and '__MACOSX' not in entry.filename
        })
        if len(roots) != 1:
            raise ValueError(f"Expected one VideoSenti layout, got {roots}. Example: {z.namelist()[:10]}")
        selected = []
        for entry in entries:
            if entry.is_dir() or not entry.filename.startswith(roots[0]):
                continue
            relative_path = PurePosixPath(entry.filename[len(roots[0]):].replace('\\', '/'))
            if relative_path.is_absolute() or '..' in relative_path.parts:
                raise ValueError(relative_path)
            is_meta = str(relative_path) in {
                'fps_dict.json', 'gt.json', 'point_label.csv', 'split_train.txt', 'split_test.txt'
            }
            is_feat = (
                len(relative_path.parts) == 4
                and relative_path.parts[0] == 'features'
                and relative_path.parts[1] in {'train', 'test'}
                and relative_path.parts[2] in {'rgb', 'logmfcc', 'img'}
                and relative_path.suffix == '.npy'
                and not relative_path.name.startswith('._')
            )
            if not (is_meta or is_feat):
                continue
            dest = (root / relative_path).resolve()
            if root not in dest.parents:
                raise ValueError(dest)
            selected.append((entry, dest))
        if not selected:
            raise ValueError("No RGB, logmfcc or face files selected")
        required_bytes = sum(entry.file_size for entry,dest_path in selected if not dest_path.exists())
        print('Extracting', len(selected), 'files, additional GB', required_bytes/1e9, flush=True)
        if required_bytes > shutil.disk_usage(root).free:
            raise OSError('Insufficient runtime space')
        for i,(entry,dest_path) in enumerate(selected):
            if dest_path.exists():
                import zlib
                with dest_path.open('rb') as f:
                    crc = 0
                    for buf in iter(lambda:f.read(1<<20), b''):
                        crc = zlib.crc32(buf, crc)
                if crc != entry.CRC or dest_path.stat().st_size != entry.file_size:
                    raise ValueError(f"Conflicting existing file {dest_path}")
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if total_size > (1 << 32) and not _valid_local_header(stream, entry.header_offset, entry, total_size):
                raise zipfile.BadZipFile(f"Invalid local header offset {entry.header_offset} for {entry.filename}")
            partial_path = dest_path.with_suffix(dest_path.suffix+'.extracting')
            with z.open(entry) as src, partial_path.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(partial_path, dest_path)
            if i % 200 == 0:
                print(i, dest_path.name, flush=True)
    return root
