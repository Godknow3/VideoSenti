import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from transformer import FSD

def positionalencoding1d(d_model, length):
    pe = torch.zeros(length, d_model)
    position = torch.arange(0, length).unsqueeze(1)
    div_term = torch.exp((torch.arange(0, d_model, 2, dtype=torch.float) *
                         -(math.log(10000.0) / d_model)))
    pe[:, 0::2] = torch.sin(position.float() * div_term)
    pe[:, 1::2] = torch.cos(position.float() * div_term)
    return pe

def time_mesh(T, device):
    x = torch.arange(T).view(1,T).repeat(T,1)
    y = torch.arange(T).view(T,1).repeat(1,T)
    
    meshs = 0.5+(torch.abs(x-y)/T).to(device)
    return meshs

class CPC(nn.Module):
    """
        Contrastive Predictive Coding: score computation. See https://arxiv.org/pdf/1807.03748.pdf.

        Args:
            x_size (int): embedding size of input modality representation x
            y_size (int): embedding size of input modality representation y
    """
    def __init__(self, x_size, y_size, num_layer=4, activation='ReLU'):
        super().__init__()
        self.x_size = x_size
        self.y_size = y_size
        self.activation = getattr(nn, activation)
        map=[]
        for _ in range(num_layer-1):
            map.append(nn.Conv1d(in_channels=self.y_size, out_channels=self.y_size, kernel_size=3,
                      stride=1, padding=1))
            map.append(self.activation())
        map.append(nn.Conv1d(in_channels=self.y_size, out_channels=self.x_size, kernel_size=3,
                      stride=1, padding=1))
        map.append(self.activation())
        self.net = nn.Sequential(*map)
        
    # Ours
    def forward(self, x, y):
        """Calulate the score 
        """
        # x = x
        # y = y
        T = x.size(1)
        # tmesh = time_mesh(T, x.device)
        x_pred = torch.flatten(self.net(y).permute(0,2,1),start_dim=0,end_dim=1).contiguous()    # bs x T, emb_size
        x = torch.flatten(x,start_dim=0,end_dim=1).contiguous() # bs x T, emb_size

        # normalize to unit sphere
        x_pred = F.normalize(x_pred, dim=-1)
        x = F.normalize(x, dim=-1)

        pos = torch.sum(x*x_pred, dim=-1)   # bs
        neg = torch.logsumexp(torch.matmul(x, x_pred.t()), dim=-1)   # bs
        nce = (neg - pos).mean()
        return nce
    

        

def audio_windows(audio, start, end, mode):
    """Use real neighbours across chunks and replicate video endpoints."""
    current = audio[:, start:end]
    if mode == "legacy":
        return current.roll(1, 1), current, current.roll(-1, 1)
    left = audio[:, max(0, start-1):max(0, end-1)]
    right = audio[:, start+1:end+1]
    if start == 0:
        left = torch.cat((current[:, :1], left), dim=1)
    if end == audio.size(1):
        right = torch.cat((right, current[:, -1:]), dim=1)
    return left, current, right


class VideoSentiClassifier(nn.Module):
    def __init__(self, len_feature, num_classes):
        super(VideoSentiClassifier, self).__init__()
        self.len_feature = len_feature
        
        # temporal embedding
        self.audio_context = "continuous"
        self.register_buffer("tpe", positionalencoding1d(60,4000).unsqueeze(0).unsqueeze(-2),
                             persistent=False)
        
        # audio branch ResNet18
        # a_resnet = torchvision.models.resnet18(pretrained=True)
        # a_conv1 = nn.Conv2d(1, 64, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False)
        # a_pool = nn.AvgPool2d(kernel_size=[1, 2])
        # a_res = [a_conv1] + list(a_resnet.children())[1:-2] + [a_pool]
        
        # audio branch 3-layer CNN
        a_l1 = [nn.Conv2d(1, 64, kernel_size=[7, 7], stride=(3, 2), padding=(3, 3)),
                nn.ReLU(),
                nn.BatchNorm2d(64),
                nn.MaxPool2d(kernel_size=[4, 4], stride=[4, 4]),
                ]
        a_l2 = [
            nn.Conv2d(64, 256, kernel_size=[3, 3], stride=(1, 1), padding=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=[1, 1], stride=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=[2, 2], stride=[2, 2])
        ]
        a_l3 = [
            nn.Conv2d(256, 512, kernel_size=[3, 3], stride=(1, 1), padding=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=[1, 1], stride=(1, 1)),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.AvgPool2d(kernel_size=[4, 3])
        ]
        
        a_res = a_l1 + a_l2 + a_l3
        self.a_extractor = nn.Sequential(*a_res)
        
        # feature align
        self.v_align = nn.Sequential(
            nn.Conv1d(in_channels=1024, out_channels=512, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU())
        self.f_align=nn.Sequential(
            nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU())
        
        # fuse conv
        self.neck = nn.Sequential(
            nn.Conv1d(in_channels=512*3, out_channels=2048, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU()
        )
        self.mulfuse = FSD()
        self.neck_mix = nn.Sequential(
            nn.Conv1d(in_channels=self.mulfuse.dim, out_channels=2048, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU()
        )

        self.rev_fa = CPC(512,2048)
        self.rev_fv = CPC(512,2048)
        self.rev_ff=CPC(512,2048)
        
        # 时间分类头：输入 [B, 2048, T]，输出 [B, C+1, T]。
        # 核大小为 1，在每个时间位置将融合表示映射为类别 logits；
        # C=2 时通道依次为负向 n、正向 p、背景，不直接预测起止时间。
        self.classifier = nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=num_classes+1, kernel_size=1,
                      stride=1, padding=0, bias=False)
        )
        # 标签分布分支：训练分支使用其输出；当前测试候选生成不使用它。
        self.distribution = nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=num_classes+1, kernel_size=1,
                      stride=1, padding=0, bias=False)
        )
        # 类别无关的情感显著性分支。注意 test_all.py 虽接收 g_sent，
        # 但实际生成候选用的是分类头的 1-background，而不是这个分支。
        self.senti=nn.Sequential(
            nn.Conv1d(in_channels=2048, out_channels=1, kernel_size=1,
                      stride=1, padding=0, bias=True)
        )
        self.drop_out = nn.Dropout(p=0.7)
        self.D=2048
        self.gamma =0.66
   
        
    def forward(self, x, istrain):
        # x 是已提取并对齐时间轴的三路特征，不是原始视频/音频。
        # B 为批大小，T 为特征时间位置数（不等同于原视频帧数）。
        # VideoSenti visual/audio/face: [B,T,1024] / [B,T,32,60] / [B,T,256]。
        cpc_loss = None
        v_fea, a_fea,f_fea = x
        if a_fea.ndim != 4 or tuple(a_fea.shape[-2:]) != (32, 60):
            raise ValueError("VideoSenti audio features must have shape [B,T,32,60]")
        B,T,H,W = a_fea.shape
        if T > self.tpe.shape[1]:
            self.tpe = positionalencoding1d(60, T)[None, :, None, :].to(a_fea)
        a_fea = a_fea + self.tpe[:, :T]
        a_fes = []
        for t in range(0,T,600):
            tlen = min(600,T-t)
            windows = audio_windows(a_fea, t, t+tlen, self.audio_context)
            a_fe = self.a_extractor(torch.cat(
                [part.reshape(B*tlen, 1, H, W) for part in windows], dim=2))
            a_fe = torch.flatten(a_fe, start_dim=1).contiguous().view(B,tlen,512)
            a_fes.append(a_fe)
        a_fea = torch.cat(a_fes,dim=1)
        # Conv1d 接收 [B,D,T]，因此前后交换时间维与通道维。
        # 三路均映射为 [B,T,512]，保留时间长度，供后续多模态融合。
        v_fea = self.v_align(v_fea.permute(0,2,1)).permute(0,2,1)
        f_fea = self.f_align(f_fea.permute(0,2,1)).permute(0,2,1)
        z_mix=self.mulfuse(a_fea,v_fea,f_fea)  # [B,T,512], current implementation
      
        # 两条特征路径：拼接路径 out 用于 feat、CPC 和 g_sent；
        # FSD 融合路径 z_mix 经 neck_mix 后用于分类与标签分布。
        # 不要将 out 误认为下方 classifier 的输入。
        x = torch.cat([a_fea,v_fea,f_fea],dim=-1)
        out = x.permute(0, 2, 1)
        out = self.neck(out)
        z_mix=self.neck_mix(z_mix.permute(0, 2, 1))
        # CPC
        # 推理时 istrain=False，不计算对比预测损失。
        if istrain:
            cpc_fa = self.rev_fa(a_fea, out)
            cpc_fv = self.rev_fv(v_fea, out)
            cpc_ff = self.rev_ff(f_fea, out)
            cpc_loss = cpc_fa + cpc_fv + cpc_ff
        feat = out.permute(0, 2, 1)
        if torch.isnan(feat).any():
            print("NaN detected in feat")
        if torch.isinf(feat).any():
            print("Inf detected in feat")
        out = self.drop_out(out)
        # z_mix: [B,2048,T] -> cas: [B,C+1,T]；尚未经过 Sigmoid。
        cas = self.classifier(z_mix)
        # cas_aug=self.classifier(z_mix).permute(0, 2, 1)
        g_sent=self.senti(out).permute(0, 2, 1)
        cas_dis = self.distribution(z_mix)
        # 统一为时间在中间的布局，方便沿时间聚合和逐时间点定位。
        cas = cas.permute(0, 2, 1)
        cas_dis = cas_dis.permute(0, 2, 1)
        return feat, cas, cas_dis,g_sent, cpc_loss

        
class Model(nn.Module):
    def __init__(self, len_feature, num_classes, r_act=8):
        super(Model, self).__init__()
        self.len_feature = len_feature
        self.num_classes = num_classes
        self.r_act =r_act # topk, set as top 1/8 of sequence
        self.cls_module = VideoSentiClassifier(len_feature, num_classes)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(p=0.5)        

    def forward(self, x, vid_labels=None):
        # 当前代码用是否传入视频标签选择训练/推理返回分支。
        # 这与 net.eval() 不同：eval() 控制 Dropout/BatchNorm 的行为，
        # 而 net(x) 不传标签才使这里的 istrain=False。
        istrain = not vid_labels is None
        # x: Batch x Time x Channel
        num_segments = x[0].shape[1]
        # 默认 r_act=8，取每类最高的约 1/8 时间响应做视频级分类。
        if num_segments < 1 or self.r_act < 1:
            raise ValueError("Nonempty features and positive r_act are required")
        k_act = max(1, num_segments // self.r_act)
        features, cas, cas_dis,g_sent, cpc_loss = self.cls_module(x, istrain)

        # cas_act = cas[:, :, :-1]
       
        g_sent=torch.sigmoid(g_sent)
        contrast_pairs = {
        }
        
        # [B,T,C+1]：每个通道独立映射到 (0,1)，不是类别间 Softmax，
        # 因此正向、负向、背景分数不要求相加为 1。
        p = self.sigmoid(cas)
        # C class * foreground/background score
        # 定位曲线 A_c(t)=p_c(t)*(1-p_bg(t))，抑制背景位置的情感响应。
        # 前 C 列 [B,T,C] 乘以广播后的前景权重 [B,T,1]。
        p_tilde = p[:,:,:-1] * (1 - p[:,:,-1].unsqueeze(2))
        # overall score cat with fg score
        # 拼回未经上述乘法处理的背景列，最终仍为 [B,T,C+1]。
        # test_all.py 会利用最后一列另建类别无关前景曲线。
        p_tilde = torch.cat((p_tilde, p[:,:,-1].unsqueeze(2)), dim=2)
        
        # 当前即使推理也计算 dis_topk，但只有训练分支使用它。
        dis_topk, _ = cas_dis[:,:,:-1].sort(descending=True, dim=1)
        dis_topk = dis_topk[:,:k_act]
        
        # 视频级分类使用原始 Sigmoid 分数，而不是背景抑制后的 CAS。
        # dim=1 表示每个类别独立沿时间排序；选出的高分位置不必连续。
        # 排序只服务于视频级分类，不会改变用于定位的 CAS 时间顺序。
        value, _ = p.sort(descending=True, dim=1)
        topk_scores = value[:,:k_act,:-1] # B topk C

        if vid_labels is None:
            # [B,K,C] -> [B,C]：局部高响应可以支持视频包含该情感，
            # 减少大量背景位置对整体平均分的稀释。
            # 网络到此仅输出分数/特征；起止边界在 test_all.py 中生成。
            v_c = torch.mean(topk_scores, dim=1) # B C
            return v_c, p_tilde, features,g_sent
        else:
            vid_ldl = torch.softmax(torch.mean(dis_topk, dim=1), dim=1)
            v_c = (torch.mean(topk_scores, dim=1) * vid_labels) + (torch.mean(p[:,:,:-1], dim=1) * (1 - vid_labels))
            cas_softmax_dis = torch.softmax(cas_dis, dim=2)
            
            return v_c, p_tilde, cas_softmax_dis, features, vid_ldl, g_sent,cpc_loss,contrast_pairs
