import hashlib, time, requests, shutil
from pathlib import Path

REVISION = '1ebbbbf910c34053df4faa3535c2db54e14b766c'
NAMES = ('VideoSenti.1ebbbbf9.zip.part_00', 'VideoSenti.zip.part_01', 'VideoSenti.zip.part_02')
SPECS = [
    (8194777988, 'd7b922d97acfdf29d282334ab2534e86037a435d72d6f9bfab7e20bafca0b918'),
    (8194777988, '25a4cc9b4a04377c3b07a68c6949d4ff4298d2fe7e88c7ed9249f87794708ad9'),
    (8194777988, 'dd67ff2e686325ee5c47a97f96fee1df516af2d23a05caeead0a86e6c9482881')]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch_parts(folder, first_only=False):
    folder = Path(folder)
    if not Path('/content/drive/MyDrive').is_dir() or folder.resolve() != Path('/content/drive/MyDrive/VideoSenti/dataset').resolve():
        raise RuntimeError("Use the confirmed Colab Drive mount")
    names = [folder / name for name in (NAMES[:1] if first_only else NAMES)]
    need = sum(n - (p.stat().st_size if p.exists() else 0) for p, (n, _) in zip(names, SPECS))
    print("Remaining GB", round(need / 1e9, 2), flush=True)
    if shutil.disk_usage(folder).free < need:
        raise OSError("Insufficient reported Drive capacity")
    for i, (dest, (size, sha)) in enumerate(zip(names, SPECS)):
        tmp = dest.with_name(dest.name + '.partial')
        url = f'https://huggingface.co/datasets/Cerilong/Sentiment_Localization/resolve/{REVISION}/VideoSenti.zip.part_{i:02}'
        if not dest.exists():
            for attempt in range(6):
                offset = tmp.stat().st_size if tmp.exists() else 0
                if offset >= size:
                    break
                try:
                    with requests.get(url, headers={'Range':f'bytes={offset}-', 'Accept-Encoding':'identity'},
                                      stream=True, timeout=(20, 120)) as r:
                        r.raise_for_status()
                        if r.status_code == 206:
                            if not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                                raise ValueError('Invalid resume offset')
                        elif offset or r.status_code != 200:
                            raise ValueError("Server did not support resume")
                        with tmp.open('ab') as f:
                            for buf in r.iter_content(8 << 20):
                                if f.tell()+len(buf)>size:
                                    raise ValueError("Unexpected archive length")
                                f.write(buf)
                                if f.tell() % (256 << 20) < len(buf):
                                    print(dest.name, f.tell(), '/', size, flush=True)
                except requests.RequestException as exc:
                    print(dest.name, type(exc).__name__, 'retry', attempt+1, flush=True)
                    time.sleep(2**attempt)
        src = dest if dest.exists() else tmp
        if not src.exists() or src.stat().st_size != size or digest(src) != sha:
            raise RuntimeError('Incomplete or invalid part: '+src.name)
        if src != dest:
            tmp.rename(dest)
        print('SHA256 OK', dest.name, sha, flush=True)
    return names
