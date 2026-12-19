"""Experimental RGB/log-Mel/face frontend. All decoding stays local."""
import os
import shutil
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'packages'))
sys.path.insert(0, str(ROOT/'third_party/i3d'))
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from pytorch_i3d import InceptionI3d

def binary(name):
    winget = Path(os.getenv('LOCALAPPDATA','.'))/'Microsoft/WinGet/Packages'
    return str(next(winget.glob('Gyan.FFmpeg_*/ffmpeg-*/bin/'+name+'.exe'),shutil.which(name) or name))


WEIGHTS = {
    'rgb_imagenet.pt':'2609088c2e8c868187c9921c50bc225329a9057ed75e76120e0b4a397a2c7538',
    'ResEmoteNetBS32.pth':'d407a2cb062c316f3e821d8c8541ac059936e4f3b968672d131f99cea76502bc',
    'model_seed_123.pkl':'3e6874d1ea339773734fe78351aa83ff889a2d3ee92ed8c120938ffac8af2273',
}


def state(name):
    p = ROOT/'weights'/name
    with p.open('rb') as f:
        if hasattr(hashlib, 'file_digest'):
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        else:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(8 << 20), b''):
                h.update(chunk)
            digest = h.hexdigest()
        if digest != WEIGHTS[name]:
            raise ValueError('权重校验失败 '+name)
    return torch.load(p, map_location='cpu', weights_only=True)


def face_embedding(images, w):
    # Reconstruct the convolutional and residual blocks from the BS32 checkpoint.
    def conv(x, prefix, bn, stride=1, padding=1):
        z=F.conv2d(x,w[prefix+'.weight'],w[prefix+'.bias'],stride,padding)
        return F.batch_norm(z,*(w[bn+'.'+key] for key in ('running_mean','running_var','weight','bias')))
    x=images
    for i in '123':
        x=F.max_pool2d(F.relu(conv(x,'conv'+i,'bn'+i)),2)
    z=x.mean((2,3))
    z=F.linear(F.relu(F.linear(z,w['se.fc.0.weight'])),w['se.fc.2.weight'])
    x=x*z.sigmoid()[:,:,None,None]
    for i in '123':
        p='res_block'+i+'.'
        z=F.relu(conv(x,p+'conv1',p+'bn1',2))
        z=conv(z,p+'conv2',p+'bn2')
        x=F.relu(z+conv(x,p+'shortcut.0',p+'shortcut.1',2,0))
    x=x.mean((2,3))
    for i in '123':
        x=F.relu(F.linear(x,w['fc'+i+'.weight'],w['fc'+i+'.bias']))
    return x


def audio_features(path, fps, n):
    # Approximate upstream log-Mel using Slaney-normalized triangular filters.
    sr=round(fps*2048)
    cmd=[binary('ffmpeg'),'-v','error','-nostdin','-protocol_whitelist','file,pipe','-f','mov','-i',str(path),
         '-map','0:a:0','-t',str(n*16/fps),'-ac','1','-ar',str(sr),'-f','f32le','pipe:1']
    raw=subprocess.check_output(cmd,timeout=150)
    audio=np.frombuffer(raw,dtype='<f4')
    if not len(audio):
        raise ValueError('视频需要音轨')
    audio=torch.from_numpy(audio.copy())
    freq=np.linspace(0,sr/2,1025)
    logstep=np.log(6.4)/27
    mel=np.linspace(0,15+np.log(sr/2000)/logstep,62)
    edges=np.where(mel<15,mel*200/3,1000*np.exp(logstep*(mel-15)))
    ramps=edges[:,None]-freq
    diff=np.diff(edges)[:,None]
    filters=np.maximum(0,np.minimum(-ramps[:-2]/diff[:-1],ramps[2:]/diff[1:]))
    filters*=2/(edges[2:]-edges[:-2])[:,None]
    spectrum=torch.stft(audio,2048,1024,window=torch.hann_window(2048),pad_mode='constant',
                        return_complex=True).abs().square()
    db=10*(torch.tensor(filters,dtype=torch.float32)@spectrum).clamp_min(1e-10).log10()
    db=db.clamp_min(db.max()-80).T.numpy()
    return np.pad(db,((0,max(0,n*32-len(db))),(0,0)),mode='edge')[:n*32].reshape(n,32,60)


def probe(path):
    args=[binary('ffprobe'),'-v','error','-protocol_whitelist','file,pipe','-f','mov','-show_streams','-show_format','-of','json',str(path)]
    info=json.loads(subprocess.check_output(args,timeout=20))
    streams=info['streams']
    if not any(s['codec_type']=='audio' for s in streams):
        raise ValueError('请选择含音轨的视频，模型需要音频特征')
    video=next((s for s in streams if s['codec_type']=='video' and not s['disposition']['attached_pic']),None)
    if video is None:
        raise ValueError('没有视频轨道')
    seconds=float(video.get('duration') or info['format']['duration'])
    fps=float(Fraction(video['avg_frame_rate']))
    if not 1<=seconds<=600 or not 1<=fps<=240:
        raise ValueError('本地版支持 1 秒至 10 分钟的常规视频')
    return seconds,min(30.,max(16.,fps))


@torch.inference_mode()
def extract(path, out, progress=print):
    torch.set_num_threads(min(8,torch.get_num_threads()))
    cv2.setNumThreads(1)
    seconds,fps=probe(path)
    model=InceptionI3d(400)
    model.load_state_dict(state('rgb_imagenet.pt'))
    model.eval()
    face=state('ResEmoteNetBS32.pth')
    detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    cmd=[binary('ffmpeg'),'-v','error','-nostdin','-protocol_whitelist','file,pipe','-f','mov','-i',str(path),
         '-map','0:v:0','-an','-t',str(seconds),'-vf',f'fps={fps},scale=224:224:force_original_aspect_ratio=increase,crop=224:224',
         '-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    visual,faces,positions=[],[],[]
    size=16*224*224*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        try:
            while True:
                buf=p.stdout.read(size*4)
                if not buf: break
                frames=np.frombuffer(buf,np.uint8).reshape(-1,224,224,3)
                if len(frames)%16:
                    frames=np.pad(frames,((0,16-len(frames)%16),(0,0),(0,0),(0,0)),mode='edge')
                clips=frames.reshape(-1,16,224,224,3)
                x=torch.from_numpy(clips.copy()).permute(0,4,1,2,3).float()/127.5-1
                visual.extend(model.extract_features(x).flatten(1).numpy())
                crops=[]
                for frame in clips[:,8]:
                    g=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
                    boxes=detector.detectMultiScale(g,1.1,5,minSize=(26,26))
                    if len(boxes):
                        x0,y0,w,h=max(boxes,key=lambda a:a[2]*a[3])
                        positions.append(len(faces))
                        crops.append(cv2.resize(g[y0:y0+h,x0:x0+w],(64,64)))
                    faces.append(np.zeros(256,dtype=np.float32))
                if crops:
                    x=torch.from_numpy(np.stack(crops)).float()[:,None].repeat(1,3,1,1)/127.5-1
                    for j,v in zip(positions[-len(crops):],face_embedding(x,face).numpy()):
                        faces[j]=v
                progress(f'提取特征 {min(seconds,len(visual)*16/fps):.1f} / {seconds:.1f} 秒')
        finally:
            p.stdout.close()
        if p.wait() or not visual: raise ValueError('视频解码失败')
    n=len(visual)
    audio=audio_features(path,fps,n)
    np.savez(out/'features.npz',rgb=visual,face=faces,audio=audio,fps=fps,seconds=seconds,face_hits=len(positions))
    progress(f'完成 {n} 个时间步，人脸检测命中 {len(positions)} 步')


if __name__=='__main__':
    extract(Path(sys.argv[1]),Path(sys.argv[2]))



