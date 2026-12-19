import requests,time,zipfile,re,zlib,struct,concurrent.futures,random
from pathlib import Path
root=Path('data')
z=zipfile.ZipFile(root/'index.bin')
size=8194777988
off=3*size-1048576
todo=[]
# 跳过校验通过的特征文件，将相邻的待下载区间合并到同一次请求。
for i, e in enumerate(z.filelist):
    if not re.fullmatch(r'VideoSenti/features/(train|test)/(logmfcc|rgb|img)/[^./][^/]*\.npy', e.filename):
        continue
    dst = root / e.filename[11:]
    if dst.exists() and zlib.crc32(dst.read_bytes()) == e.CRC:
        continue
    start = off + e.header_offset
    end = off + z.filelist[i + 1].header_offset
    assert end - start - e.compress_size < 2048, (start, end)
    if not todo or end - todo[-1][0] > 24 * 1024**2 or start - todo[-1][1] > 10240:
        todo.append([start, end, []])
    todo[-1][1] = end
    todo[-1][2].append((start, e, dst))
print(len(todo), sum(b - a for a, b, _ in todo), flush=True)


def pull(job):
    start_byte, end_byte, items = job
    part = start_byte // size
    url = f'https://huggingface.co/datasets/Cerilong/Sentiment_Localization/resolve/1ebbbbf910c34053df4faa3535c2db54e14b766c/VideoSenti.zip.part_{part:02}'
    span = f'{start_byte % size}-{(end_byte - 1) % size}'
    for attempt in range(8):
        try:
            with requests.get(
                url + ('' if not attempt else f'?download=true&start={start_byte}'),
                headers={'Range': 'bytes=' + span, 'Accept-Encoding': 'identity'},
                timeout=(15, 55),
                stream=True,
            ) as response:
                assert response.status_code == 206 and response.headers['Content-Range'].startswith(
                    'bytes ' + span + '/'
                ), (response.status_code, response.headers.get('Content-Range'))
                data = response.content
                assert len(data) == end_byte - start_byte
            # 按 ZIP 本地文件头定位压缩数据，解压后校验大小和 CRC。
            for file_offset, entry, target in items:
                offset = file_offset - start_byte
                assert data[offset:offset + 4] == b'PK\x03\x04', offset
                name_size, extra_size = struct.unpack_from('<HH', data, offset + 26)
                assert data[offset + 30:offset + 30 + name_size].decode() == entry.filename
                offset += 30 + name_size + extra_size
                payload = data[offset:offset + entry.compress_size]
                if entry.compress_type == 8:
                    payload = zlib.decompress(payload, -15)
                assert len(payload) == entry.file_size and zlib.crc32(payload) == entry.CRC
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            print('ok', start_byte, len(items), flush=True)
            return
        except Exception as ex:
            print('retry', attempt, start_byte, type(ex).__name__, str(ex)[:80], flush=True)
            time.sleep(min(10, 2**attempt) + random.random())
    raise RuntimeError(start_byte)

with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(pull,todo))
print('complete',len(list(root.rglob('*.npy'))))
