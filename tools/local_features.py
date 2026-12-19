"""在本机解码视频，提取 RGB、对数梅尔频谱和人脸特征，供实验性推理使用。"""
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
    weights_path = ROOT/'weights'/name
    with weights_path.open('rb') as weights_file:
        if hasattr(hashlib, 'file_digest'):
            digest = hashlib.file_digest(weights_file, 'sha256').hexdigest()
        else:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: weights_file.read(8 << 20), b''):
                hasher.update(chunk)
            digest = hasher.hexdigest()
        if digest != WEIGHTS[name]:
            raise ValueError('权重校验失败 '+name)
    return torch.load(weights_path, map_location='cpu', weights_only=True)


def face_embedding(images, w):
    # 按 BS32 权重文件中的层名还原卷积块和残差块。
    def conv(x, prefix, bn, stride=1, padding=1):
        convolved=F.conv2d(x,w[prefix+'.weight'],w[prefix+'.bias'],stride,padding)
        return F.batch_norm(convolved,*(w[bn+'.'+key] for key in ('running_mean','running_var','weight','bias')))
    features=images
    for i in '123':
        features=F.max_pool2d(F.relu(conv(features,'conv'+i,'bn'+i)),2)
    branch_output=features.mean((2,3))
    branch_output=F.linear(F.relu(F.linear(branch_output,w['se.fc.0.weight'])),w['se.fc.2.weight'])
    features=features*branch_output.sigmoid()[:,:,None,None]
    for i in '123':
        prefix='res_block'+i+'.'
        branch_output=F.relu(conv(features,prefix+'conv1',prefix+'bn1',2))
        branch_output=conv(branch_output,prefix+'conv2',prefix+'bn2')
        features=F.relu(branch_output+conv(features,prefix+'shortcut.0',prefix+'shortcut.1',2,0))
    features=features.mean((2,3))
    for i in '123':
        features=F.relu(F.linear(features,w['fc'+i+'.weight'],w['fc'+i+'.bias']))
    return features


def audio_features(path, fps, n):
    # 用 Slaney 归一化的三角滤波器组近似复现原始对数梅尔频谱。
    sample_rate=round(fps*2048)
    cmd=[binary('ffmpeg'),'-v','error','-nostdin','-protocol_whitelist','file,pipe','-f','mov','-i',str(path),
         '-map','0:a:0','-t',str(n*16/fps),'-ac','1','-ar',str(sample_rate),'-f','f32le','pipe:1']
    raw=subprocess.check_output(cmd,timeout=150)
    audio=np.frombuffer(raw,dtype='<f4')
    if not len(audio):
        raise ValueError('视频需要音轨')
    audio=torch.from_numpy(audio.copy())
    bin_hz=np.linspace(0,sample_rate/2,1025)
    log_step=np.log(6.4)/27
    mel=np.linspace(0,15+np.log(sample_rate/2000)/log_step,62)
    edges_hz=np.where(mel<15,mel*200/3,1000*np.exp(log_step*(mel-15)))
    ramps=edges_hz[:,None]-bin_hz
    band_widths=np.diff(edges_hz)[:,None]
    filters=np.maximum(0,np.minimum(-ramps[:-2]/band_widths[:-1],ramps[2:]/band_widths[1:]))
    filters*=2/(edges_hz[2:]-edges_hz[:-2])[:,None]
    spectrum=torch.stft(audio,2048,1024,window=torch.hann_window(2048),pad_mode='constant',
                        return_complex=True).abs().square()
    mel_db=10*(torch.tensor(filters,dtype=torch.float32)@spectrum).clamp_min(1e-10).log10()
    mel_db=mel_db.clamp_min(mel_db.max()-80).T.numpy()
    return np.pad(mel_db,((0,max(0,n*32-len(mel_db))),(0,0)),mode='edge')[:n*32].reshape(n,32,60)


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
    rgb_model=InceptionI3d(400)
    rgb_model.load_state_dict(state('rgb_imagenet.pt'))
    rgb_model.eval()
    face_weights=state('ResEmoteNetBS32.pth')
    detector=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    cmd=[binary('ffmpeg'),'-v','error','-nostdin','-protocol_whitelist','file,pipe','-f','mov','-i',str(path),
         '-map','0:v:0','-an','-t',str(seconds),'-vf',f'fps={fps},scale=224:224:force_original_aspect_ratio=increase,crop=224:224',
         '-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    visual,faces,face_indices=[],[],[]
    bytes_per_clip=16*224*224*3
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as decoder:
        try:
            while True:
                frame_bytes=decoder.stdout.read(bytes_per_clip*4)
                if not frame_bytes: break
                frames=np.frombuffer(frame_bytes,np.uint8).reshape(-1,224,224,3)
                if len(frames)%16:
                    frames=np.pad(frames,((0,16-len(frames)%16),(0,0),(0,0),(0,0)),mode='edge')
                clips=frames.reshape(-1,16,224,224,3)
                # 把每段 16 帧的 RGB 数据转为模型要求的 [批量, 通道, 时间, 高, 宽]。
                input_batch=torch.from_numpy(clips.copy()).permute(0,4,1,2,3).float()/127.5-1
                visual.extend(rgb_model.extract_features(input_batch).flatten(1).numpy())
                crops=[]
                # 每段取第 9 帧检测人脸。检测到多张脸时保留面积最大的一张。
                for frame in clips[:,8]:
                    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
                    boxes=detector.detectMultiScale(gray,1.1,5,minSize=(26,26))
                    if len(boxes):
                        x0,y0,width,height=max(boxes,key=lambda a:a[2]*a[3])
                        face_indices.append(len(faces))
                        crops.append(cv2.resize(gray[y0:y0+height,x0:x0+width],(64,64)))
                    faces.append(np.zeros(256,dtype=np.float32))
                # 只对检测到的人脸计算特征，其余时间步保留零向量。
                if crops:
                    input_batch = (
                        torch.from_numpy(np.stack(crops)).float()[:, None].repeat(1, 3, 1, 1)
                        / 127.5 - 1
                    )
                    for step, embedding in zip(
                        face_indices[-len(crops):], face_embedding(input_batch, face_weights).numpy()
                    ):
                        faces[step] = embedding
                progress(f'提取特征 {min(seconds,len(visual)*16/fps):.1f} / {seconds:.1f} 秒')
        finally:
            decoder.stdout.close()
        if decoder.wait() or not visual:
            raise ValueError('视频解码失败')
    num_steps = len(visual)
    audio = audio_features(path, fps, num_steps)
    np.savez(
        out / 'features.npz', rgb=visual, face=faces, audio=audio,
        fps=fps, seconds=seconds, face_hits=len(face_indices)
    )
    progress(f'完成 {num_steps} 个时间步，人脸检测命中 {len(face_indices)} 步')


if __name__=='__main__':
    extract(Path(sys.argv[1]),Path(sys.argv[2]))



