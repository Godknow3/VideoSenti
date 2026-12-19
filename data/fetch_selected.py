import requests,time,zipfile,re,zlib,struct,concurrent.futures,random
from pathlib import Path
root=Path('data')
z=zipfile.ZipFile(root/'index.bin')
size=8194777988
off=3*size-1048576
todo=[]
for i,e in enumerate(z.filelist):
 if not re.fullmatch(r'VideoSenti/features/(train|test)/(logmfcc|rgb|img)/[^./][^/]*\.npy',e.filename):continue
 dst=root/e.filename[11:]
 if dst.exists() and zlib.crc32(dst.read_bytes())==e.CRC:continue
 start=off+e.header_offset
 end=off+z.filelist[i+1].header_offset
 assert end-start-e.compress_size<2048,(start,end)
 if not todo or end-todo[-1][0]>24*1024**2 or start-todo[-1][1]>10240:todo.append([start,end,[]])
 todo[-1][1]=end
 todo[-1][2].append((start,e,dst))
print(len(todo),sum(b-a for a,b,_ in todo),flush=True)
def pull(job):
 a,b,items=job
 part=a//size
 url=f'https://huggingface.co/datasets/Cerilong/Sentiment_Localization/resolve/1ebbbbf910c34053df4faa3535c2db54e14b766c/VideoSenti.zip.part_{part:02}'
 span=f'{a%size}-{(b-1)%size}'
 for k in range(8):
  try:
   with requests.get(url+('' if not k else f'?download=true&start={a}'),headers={'Range':'bytes='+span,'Accept-Encoding':'identity'},timeout=(15,55),stream=True) as r:
    assert r.status_code==206 and r.headers['Content-Range'].startswith('bytes '+span+'/'),(r.status_code,r.headers.get('Content-Range'))
    data=r.content
    assert len(data)==b-a
   for pos,e,dst in items:
    i=pos-a
    assert data[i:i+4]==b'PK\x03\x04',i
    n,m=struct.unpack_from('<HH',data,i+26)
    assert data[i+30:i+30+n].decode()==e.filename
    i+=30+n+m
    payload=data[i:i+e.compress_size]
    if e.compress_type==8:payload=zlib.decompress(payload,-15)
    assert len(payload)==e.file_size and zlib.crc32(payload)==e.CRC
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_bytes(payload)
   print('ok',a,len(items),flush=True)
   return
  except Exception as ex:
   print('retry',k,a,type(ex).__name__,str(ex)[:80],flush=True)
   time.sleep(min(10,2**k)+random.random())
 raise RuntimeError(a)
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(pull,todo))
print('complete',len(list(root.rglob('*.npy'))))
