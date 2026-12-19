import hashlib, time, requests, shutil
from pathlib import Path

REVISION = '1ebbbbf910c34053df4faa3535c2db54e14b766c'
NAMES = ('VideoSenti.1ebbbbf9.zip.part_00', 'VideoSenti.zip.part_01', 'VideoSenti.zip.part_02')
SPECS = [
    (8194777988, 'd7b922d97acfdf29d282334ab2534e86037a435d72d6f9bfab7e20bafca0b918'),
    (8194777988, '25a4cc9b4a04377c3b07a68c6949d4ff4298d2fe7e88c7ed9249f87794708ad9'),
    (8194777988, 'dd67ff2e686325ee5c47a97f96fee1df516af2d23a05caeead0a86e6c9482881')]


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def fetch_parts(folder, first_only=False):
    folder = Path(folder)
    if not Path('/content/drive/MyDrive').is_dir() or folder.resolve() != Path('/content/drive/MyDrive/VideoSenti/dataset').resolve():
        raise RuntimeError("Use the confirmed Colab Drive mount")
    part_paths = [folder / name for name in (NAMES[:1] if first_only else NAMES)]
    remaining_bytes = sum(
        size - (part.stat().st_size if part.exists() else 0)
        for part, (size, _) in zip(part_paths, SPECS)
    )
    print("Remaining GB", round(remaining_bytes / 1e9, 2), flush=True)
    if shutil.disk_usage(folder).free < remaining_bytes:
        raise OSError("Insufficient reported Drive capacity")
    # 每个分卷先写入临时文件，大小和 SHA256 都匹配后再改名。
    for i, (dest, (size, expected_sha256)) in enumerate(zip(part_paths, SPECS)):
        partial_path = dest.with_name(dest.name + '.partial')
        url = f'https://huggingface.co/datasets/Cerilong/Sentiment_Localization/resolve/{REVISION}/VideoSenti.zip.part_{i:02}'
        if not dest.exists():
            for attempt in range(6):
                offset = partial_path.stat().st_size if partial_path.exists() else 0
                if offset >= size:
                    break
                try:
                    with requests.get(url, headers={'Range':f'bytes={offset}-', 'Accept-Encoding':'identity'},
                                      stream=True, timeout=(20, 120)) as response:
                        response.raise_for_status()
                        if response.status_code == 206:
                            if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                                raise ValueError('Invalid resume offset')
                        elif offset or response.status_code != 200:
                            raise ValueError("Server did not support resume")
                        with partial_path.open('ab') as output:
                            for chunk in response.iter_content(8 << 20):
                                if output.tell()+len(chunk)>size:
                                    raise ValueError("Unexpected archive length")
                                output.write(chunk)
                                if output.tell() % (256 << 20) < len(chunk):
                                    print(dest.name, output.tell(), '/', size, flush=True)
                except requests.RequestException as exc:
                    print(dest.name, type(exc).__name__, 'retry', attempt+1, flush=True)
                    time.sleep(2**attempt)
        candidate = dest if dest.exists() else partial_path
        if not candidate.exists() or candidate.stat().st_size != size or digest(candidate) != expected_sha256:
            raise RuntimeError('Incomplete or invalid part: '+candidate.name)
        if candidate != dest:
            partial_path.rename(dest)
        print('SHA256 OK', dest.name, expected_sha256, flush=True)
    return part_paths
