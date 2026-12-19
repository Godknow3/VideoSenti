import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np

import math

import sys

# 多头注意力的实现改编自 fairseq。


class MultiheadAttention(nn.Module):
    """支持自注意力和交叉注意力的多头注意力层。"""

    def __init__(self, embed_dim, num_heads, attn_dropout=0.,
                 bias=True, add_bias_kv=False, add_zero_attn=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        self.scaling = self.head_dim ** -0.5

        self.in_proj_weight = Parameter(torch.Tensor(3 * embed_dim, embed_dim))
        self.register_parameter('in_proj_bias', None)
        if bias:
            self.in_proj_bias = Parameter(torch.Tensor(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        if add_bias_kv:
            self.bias_k = Parameter(torch.Tensor(1, 1, embed_dim))
            self.bias_v = Parameter(torch.Tensor(1, 1, embed_dim))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(self, query, key, value, attn_mask=None):
        """按查询、键和值计算注意力，三个输入的维度顺序均为 [时间步, 批大小, 通道数]。

        将形状为 [查询长度, 键长度] 的掩码叠加到相似度上。返回每个查询位置的特征，
        以及所有注意力头的平均权重 [批大小, 查询长度, 键长度]。
        """
        shared_qkv_input = query.data_ptr() == key.data_ptr() == value.data_ptr()
        shared_kv_input = key.data_ptr() == value.data_ptr()

        query_length, batch_size, embed_dim = query.size()
        assert embed_dim == self.embed_dim
        assert list(query.size()) == [query_length, batch_size, embed_dim]
        assert key.size() == value.size()

        _saved_state = None

        if shared_qkv_input:
            # 自注意力的查询、键和值来自同一输入，可以一次完成投影。
            q, k, v = self.in_proj_qkv(query)
        elif shared_kv_input:
            # 键和值共享输入，查询单独投影。
            q = self.in_proj_q(query)

            if key is None:
                assert value is None
                k = v = None
            else:
                k, v = self.in_proj_kv(key)
        else:
            q = self.in_proj_q(query)
            k = self.in_proj_k(key)
            v = self.in_proj_v(value)
        q = q * self.scaling

        if self.bias_k is not None:
            assert self.bias_v is not None
            k = torch.cat([k, self.bias_k.repeat(1, batch_size, 1)])
            v = torch.cat([v, self.bias_v.repeat(1, batch_size, 1)])
            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)

        # 合并批次和注意力头两个维度，便于用批量矩阵乘法计算每个头的相似度。
        q = q.contiguous().view(query_length, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        if k is not None:
            k = k.contiguous().view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        if v is not None:
            v = v.contiguous().view(-1, batch_size * self.num_heads, self.head_dim).transpose(0, 1)

        key_length = k.size(1)

        if self.add_zero_attn:
            key_length += 1
            k = torch.cat([k, k.new_zeros((k.size(0), 1) + k.size()[2:])], dim=1)
            v = torch.cat([v, v.new_zeros((v.size(0), 1) + v.size()[2:])], dim=1)
            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)

        attn_weights = torch.bmm(q, k.transpose(1, 2))
        assert list(attn_weights.size()) == [batch_size * self.num_heads, query_length, key_length]

        if attn_mask is not None:
            try:
                attn_weights += attn_mask.unsqueeze(0)
            except:
                print(attn_weights.shape)
                print(attn_mask.unsqueeze(0).shape)
                assert False

        attn_weights = F.softmax(attn_weights.float(), dim=-1).type_as(attn_weights)
        attn_weights = F.dropout(attn_weights, p=self.attn_dropout, training=self.training)

        attended_values = torch.bmm(attn_weights, v)
        assert list(attended_values.size()) == [batch_size * self.num_heads, query_length, self.head_dim]

        attended_values = attended_values.transpose(0, 1).contiguous().view(query_length, batch_size, embed_dim)
        attended_values = self.out_proj(attended_values)

        # 输出特征拼接各头的结果，返回的注意力权重对各头取均值。
        attn_weights = attn_weights.view(batch_size, self.num_heads, query_length, key_length)
        attn_weights = attn_weights.sum(dim=1) / self.num_heads
        return attended_values, attn_weights

    def in_proj_qkv(self, query):
        return self._in_proj(query).chunk(3, dim=-1)

    def in_proj_kv(self, key):
        return self._in_proj(key, start=self.embed_dim).chunk(2, dim=-1)

    def in_proj_q(self, query, **kwargs):
        return self._in_proj(query, end=self.embed_dim, **kwargs)

    def in_proj_k(self, key):
        return self._in_proj(key, start=self.embed_dim, end=2 * self.embed_dim)

    def in_proj_v(self, value):
        return self._in_proj(value, start=2 * self.embed_dim)

    def _in_proj(self, input, start=0, end=None, **kwargs):
        weight = kwargs.get('weight', self.in_proj_weight)
        bias = kwargs.get('bias', self.in_proj_bias)
        weight = weight[start:end, :]
        if bias is not None:
            bias = bias[start:end]
        return F.linear(input, weight, bias)


# 位置编号和正弦位置编码的实现改编自 fairseq。

def make_positions(tensor, padding_idx, left_pad):
    """从 padding_idx + 1 开始给有效位置编号，左侧填充时扣除每行的填充长度。"""
    position_limit = padding_idx + 1 + tensor.size(1)
    valid_mask = tensor.ne(padding_idx)
    positions = torch.arange(padding_idx + 1, position_limit, device=tensor.device,
                             dtype=tensor.dtype).expand_as(tensor)
    if left_pad:
        positions = positions - valid_mask.size(1) + valid_mask.long().sum(dim=1).unsqueeze(1)
    position_ids = tensor.clone()
    return position_ids.masked_scatter_(valid_mask, positions[valid_mask]).long()


class SinusoidalPositionalEmbedding(nn.Module):
    """按输入序列长度生成正弦位置编码，填充位置的编码为零。"""

    def __init__(self, embedding_dim, padding_idx=0, left_pad=0, init_size=128):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.left_pad = left_pad
        self.weights = dict()  # 多设备训练时，每个设备单独缓存编码表。
        self.register_buffer('_float_tensor', torch.FloatTensor(1))

    @staticmethod
    def get_embedding(num_embeddings, embedding_dim, padding_idx=None):
        """沿通道维拼接正弦和余弦分量，沿用 tensor2tensor 的频率设置。"""
        half_dim = embedding_dim // 2
        encoding = math.log(10000) / (half_dim - 1)
        encoding = torch.exp(torch.arange(half_dim, dtype=torch.float) * -encoding)
        encoding = torch.arange(num_embeddings, dtype=torch.float).unsqueeze(1) * encoding.unsqueeze(0)
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=1).view(num_embeddings, -1)
        if embedding_dim % 2 == 1:
            # 通道数为奇数时，补一列零以恢复指定维度。
            encoding = torch.cat([encoding, torch.zeros(num_embeddings, 1)], dim=1)
        if padding_idx is not None:
            encoding[padding_idx, :] = 0
        return encoding

    def forward(self, input):
        """根据 [B,T] 的输入查表，返回 [B,T,D] 的位置编码。"""
        batch_size, num_steps = input.size()
        table_size = self.padding_idx + 1 + num_steps
        device = input.get_device()

        # 仅在当前设备没有缓存或缓存长度不足时重建编码表。
        if device not in self.weights or table_size > self.weights[device].size(0):
            self.weights[device] = SinusoidalPositionalEmbedding.get_embedding(
                table_size,
                self.embedding_dim,
                self.padding_idx,
            )

        self.weights[device] = self.weights[device].type_as(self._float_tensor)
        positions = make_positions(input, self.padding_idx, self.left_pad)
        flat_positions = positions.reshape(-1)
        return self.weights[device].index_select(0, flat_positions).reshape(batch_size, num_steps, -1).detach()

    def max_positions(self):
        """返回位置编码支持的最大序列长度。"""
        return int(1e5)


class TransformerEncoder(nn.Module):
    """在时间轴上堆叠 Transformer 编码层。

    可分别为输入特征、注意力权重、前馈网络和残差分支设置随机失活概率。
    启用 attn_mask 后，注意力会屏蔽未来位置。
    """

    def __init__(self, embed_dim, num_heads, layers, attn_dropout=0.0, relu_dropout=0.0, res_dropout=0.0,
                 embed_dropout=0.0, attn_mask=False):
        super().__init__()
        self.dropout = embed_dropout
        self.attn_dropout = attn_dropout
        self.embed_dim = embed_dim
        if isinstance(embed_dim, torch.Tensor):
            embed_dim = embed_dim.item()
        self.embed_scale = math.sqrt(embed_dim)
        self.embed_positions = SinusoidalPositionalEmbedding(embed_dim)

        self.attn_mask = attn_mask

        self.layers = nn.ModuleList([])
        for layer in range(layers):
            new_layer = TransformerEncoderLayer(embed_dim,
                                                num_heads=num_heads,
                                                attn_dropout=attn_dropout,
                                                relu_dropout=relu_dropout,
                                                res_dropout=res_dropout,
                                                attn_mask=attn_mask)
            self.layers.append(new_layer)

        self.register_buffer('version', torch.Tensor([2]))
        self.normalize = True
        if self.normalize:
            self.layer_norm = LayerNorm(embed_dim)

    def forward(self, x_in, x_in_k=None, x_in_v=None):
        """输入和输出均按 [时间步, 批大小, 通道数] 排列。

        若同时传入键和值，各层沿用这两组特征，仅更新查询序列。
        只传入 x_in 时，每层都从上一层的输出生成查询、键和值。
        """
        # 以输入的首通道识别填充位置，为有效时间步加上位置编码。
        query_features = self.embed_scale * x_in
        if self.embed_positions is not None:
            query_features += self.embed_positions(x_in.transpose(0, 1)[:, :, 0]).transpose(0, 1)
        query_features = F.dropout(query_features, p=self.dropout, training=self.training)

        if x_in_k is not None and x_in_v is not None:
            key_features = self.embed_scale * x_in_k
            value_features = self.embed_scale * x_in_v
            if self.embed_positions is not None:
                key_features += self.embed_positions(x_in_k.transpose(0, 1)[:, :, 0]).transpose(0, 1)
                value_features += self.embed_positions(x_in_v.transpose(0, 1)[:, :, 0]).transpose(0, 1)
            key_features = F.dropout(key_features, p=self.dropout, training=self.training)
            value_features = F.dropout(value_features, p=self.dropout, training=self.training)

        # 长序列训练时在反向传播中重算各层的中间结果，以降低显存占用。
        for layer in self.layers:
            layer_inputs = (query_features, key_features, value_features) if x_in_k is not None and x_in_v is not None else (query_features,)
            if self.training and torch.is_grad_enabled() and query_features.shape[0] >= 512:
                query_features = checkpoint(layer, *layer_inputs, use_reentrant=False)
            else:
                query_features = layer(*layer_inputs)

        if self.normalize:
            query_features = self.layer_norm(query_features)

        return query_features

    def max_positions(self):
        """返回编码器和位置编码共同支持的最大输入长度。"""
        if self.embed_positions is None:
            return self.max_source_positions
        return min(self.max_source_positions, self.embed_positions.max_positions())


class TransformerEncoderLayer(nn.Module):
    """编码层依次执行多头注意力和前馈网络，默认在两个子层前做层归一化。"""

    def __init__(self, embed_dim, num_heads=4, attn_dropout=0.1, relu_dropout=0.1, res_dropout=0.1,
                 attn_mask=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.self_attn = MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            attn_dropout=attn_dropout
        )
        self.attn_mask = attn_mask

        self.relu_dropout = relu_dropout
        self.res_dropout = res_dropout
        self.normalize_before = True

        # 前馈网络先将通道数扩大四倍，再投影回输入维度。
        self.fc1 = Linear(self.embed_dim, 4 * self.embed_dim)
        self.fc2 = Linear(4 * self.embed_dim, self.embed_dim)
        self.layer_norms = nn.ModuleList([LayerNorm(self.embed_dim) for _ in range(2)])

    def forward(self, x, x_k=None, x_v=None):
        """查询序列 x 的形状为 [T,B,D]。传入外部键和值时，输出仍保留查询序列的长度。"""
        residual = x
        x = self.maybe_layer_norm(0, x, before=True)
        attention_mask = buffered_future_mask(x, x_k) if self.attn_mask else None
        if x_k is None and x_v is None:
            x, _ = self.self_attn(query=x, key=x, value=x, attn_mask=attention_mask)
        else:
            x_k = self.maybe_layer_norm(0, x_k, before=True)
            x_v = self.maybe_layer_norm(0, x_v, before=True)
            x, _ = self.self_attn(query=x, key=x_k, value=x_v, attn_mask=attention_mask)
        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x
        x = self.maybe_layer_norm(0, x, after=True)

        residual = x
        x = self.maybe_layer_norm(1, x, before=True)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.relu_dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x
        x = self.maybe_layer_norm(1, x, after=True)
        return x

    def maybe_layer_norm(self, i, x, before=False, after=False):
        assert before ^ after
        if after ^ self.normalize_before:
            return self.layer_norms[i](x)
        else:
            return x


def fill_with_neg_inf(t):
    """先用单精度填入负无穷，再转回原始精度，兼容半精度输入。"""
    return t.float().fill_(float('-inf')).type_as(t)


def buffered_future_mask(tensor, tensor2=None):
    """生成加性掩码，查询和键长度不同时按长度差偏移上三角区域。"""
    query_length = key_length = tensor.size(0)
    if tensor2 is not None:
        key_length = tensor2.size(0)
    future_mask = torch.triu(
        fill_with_neg_inf(torch.ones(query_length, key_length)), 1 + abs(key_length - query_length)
    )
    future_mask = future_mask.to(tensor.device)
    return future_mask[:query_length, :key_length]


def Linear(in_features, out_features, bias=True):
    layer = nn.Linear(in_features, out_features, bias)
    nn.init.xavier_uniform_(layer.weight)
    if bias:
        nn.init.constant_(layer.bias, 0.)
    return layer


def LayerNorm(embedding_dim):
    layer = nn.LayerNorm(embedding_dim)
    return layer


class SGPBlock(nn.Module):
    """用两种宽度的时序卷积提取局部信息，结合全局通道权重更新特征。"""

    def __init__(
            self,
            n_embd,  # 输入通道数
            kernel_size=3,  # 短窗口卷积核宽度
            n_ds_stride=1,  # 时间轴下采样步长
            k=1.5,  # 长窗口卷积核的宽度系数
            group=1,  # 前馈网络的卷积分组数
            n_out=None,  # 输出通道数，默认与输入相同
            n_hidden=None,  # 前馈网络隐藏层通道数
            path_pdrop=0.0,  # 残差分支的随机丢弃概率
            act_layer=nn.GELU,  # 前馈网络的激活函数
            downsample_type='max',
            init_conv_vars=1  # 卷积权重初始化所用正态分布的标准差
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = n_ds_stride

        if n_out is None:
            n_out = n_embd

        self.ln = LayerNorm(n_embd)

        self.gn = nn.GroupNorm(16, n_embd)

        assert kernel_size % 2 == 1
        # 把长窗口宽度调整为奇数，便于在时间轴两侧对称填充。
        wide_kernel_size = round((kernel_size + 1) * k)
        wide_kernel_size = wide_kernel_size + 1 if wide_kernel_size % 2 == 0 else wide_kernel_size

        self.psi = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.fc = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)
        self.convw = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.convkw = nn.Conv1d(n_embd, n_embd, wide_kernel_size, stride=1, padding=wide_kernel_size // 2, groups=n_embd)
        self.global_fc = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)

        # 步长大于 1 时，先对时间轴下采样。
        if n_ds_stride > 1:
            if downsample_type == 'max':
                kernel_size, stride, padding = \
                    n_ds_stride + 1, n_ds_stride, (n_ds_stride + 1) // 2
                self.downsample = nn.MaxPool1d(
                    kernel_size, stride=stride, padding=padding)
                self.stride = stride
            elif downsample_type == 'avg':
                self.downsample = nn.Sequential(nn.AvgPool1d(n_ds_stride, stride=n_ds_stride, padding=0),
                                                nn.Conv1d(n_embd, n_embd, 1, 1, 0))
                self.stride = n_ds_stride
            else:
                raise NotImplementedError("downsample type error")
        else:
            self.downsample = nn.Identity()
            self.stride = 1

        # 用两个逐点卷积实现前馈网络。
        if n_hidden is None:
            n_hidden = 4 * n_embd
        if n_out is None:
            n_out = n_embd

        self.mlp = nn.Sequential(
            nn.Conv1d(n_embd, n_hidden, 1, groups=group),
            act_layer(),
            nn.Conv1d(n_hidden, n_out, 1, groups=group),
        )

        if path_pdrop > 0.0:
            self.drop_path_out = AffineDropPath(n_embd, drop_prob=path_pdrop)
            self.drop_path_mlp = AffineDropPath(n_out, drop_prob=path_pdrop)
        else:
            self.drop_path_out = nn.Identity()
            self.drop_path_mlp = nn.Identity()

        self.act = act_layer()
        self.reset_params(init_conv_vars=init_conv_vars)

    def reset_params(self, init_conv_vars=0):
        torch.nn.init.normal_(self.psi.weight, 0, init_conv_vars)
        torch.nn.init.normal_(self.fc.weight, 0, init_conv_vars)
        torch.nn.init.normal_(self.convw.weight, 0, init_conv_vars)
        torch.nn.init.normal_(self.convkw.weight, 0, init_conv_vars)
        torch.nn.init.normal_(self.global_fc.weight, 0, init_conv_vars)
        torch.nn.init.constant_(self.psi.bias, 0)
        torch.nn.init.constant_(self.fc.bias, 0)
        torch.nn.init.constant_(self.convw.bias, 0)
        torch.nn.init.constant_(self.convkw.bias, 0)
        torch.nn.init.constant_(self.global_fc.bias, 0)

    def forward(self, x, mask):
        # 输入按 [批大小, 通道数, 时间步] 排列，掩码随特征一起下采样。
        _batch_size, _channels, num_steps = x.shape
        x = self.downsample(x)
        out_mask = F.interpolate(
            mask.to(x.dtype),
            size=torch.div(num_steps, self.stride, rounding_mode='trunc'),
            mode='nearest'
        ).detach()

        features = self.ln(x)
        local_gate = self.psi(features)
        pointwise = self.fc(features)
        short_context = self.convw(features)
        wide_context = self.convkw(features)
        global_gate = torch.relu(self.global_fc(features.mean(dim=-1, keepdim=True)))
        features = pointwise * global_gate + (short_context + wide_context) * local_gate + features

        features = x * out_mask + self.drop_path_out(features)
        features = features + self.drop_path_mlp(self.mlp(self.gn(features)))

        return features, out_mask.bool()


class GlobalContextAwareUnit(nn.Module):
    def __init__(self, feature_dim):
        super(GlobalContextAwareUnit, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(feature_dim, feature_dim, kernel_size=(1, 1))

    def forward(self, x):
        # 沿时间维做全局平均池化，为每个通道生成一个上下文特征。
        x = x.permute(0, 2, 1).unsqueeze(-1)
        x = self.avg_pool(x).squeeze(-1).unsqueeze(-1)
        x = self.conv(x)
        return x


class CrossModalAwareUnit(nn.Module):
    def __init__(self, feature_dim):
        super(CrossModalAwareUnit, self).__init__()
        self.conv = nn.Conv2d(feature_dim, feature_dim, kernel_size=(1, 1))

    def forward(self, x):
        # 逐时间步投影通道，输出形状为 [B,D,T]。
        x = x.permute(0, 2, 1).unsqueeze(3)
        x = self.conv(x).squeeze(-1)
        return x


class CCM(nn.Module):
    def __init__(self, feature_dim):
        super(CCM, self).__init__()
        self.global_context_aware_rgb = GlobalContextAwareUnit(feature_dim)
        self.cross_modal_aware_flow = CrossModalAwareUnit(feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, x_rgb, x_flow):
        # 两路输入均为 [B,T,D]。
        global_context_rgb = self.global_context_aware_rgb(x_rgb)
        cross_modal_context_flow = self.cross_modal_aware_flow(x_flow)
        global_context_rgb = global_context_rgb.squeeze(-1).squeeze(-1).unsqueeze(-1)
        # 用整段视频的 RGB 通道权重调节每个时间步的光流特征。
        channel_descriptor = torch.sigmoid(global_context_rgb) * cross_modal_context_flow
        channel_descriptor = channel_descriptor.permute(0, 2, 1)
        enhanced_features_rgb = channel_descriptor + x_rgb

        return enhanced_features_rgb


class AttentionUnit(nn.Module):
    def __init__(self, feature_dim):
        super(AttentionUnit, self).__init__()
        self.conv1 = nn.Conv2d(feature_dim, 512, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(512, 1, kernel_size=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = torch.sigmoid(self.conv3(x))
        return x


class DualModalAttention(nn.Module):
    def __init__(self, feature_dim):
        super(DualModalAttention, self).__init__()
        self.attention_unit_rgb = AttentionUnit(feature_dim)
        self.attention_unit_flow = AttentionUnit(feature_dim)

    def forward(self, x_rgb, x_flow):
        # 将两路特征整理为二维卷积所需的四维输入。
        batch_size, num_steps, channels = x_rgb.size()
        x_rgb = x_rgb.view(batch_size, channels, num_steps, 1)
        x_flow = x_flow.view(batch_size, channels, num_steps, 1)
        attention_rgb = self.attention_unit_rgb(x_rgb)
        attention_flow = self.attention_unit_flow(x_flow)
        # 每路返回一条长度为 num_steps 的时间权重序列。
        attention_rgb = attention_rgb.squeeze(-1).view(batch_size, num_steps)
        attention_flow = attention_flow.squeeze(-1).view(batch_size, num_steps)
        return attention_rgb, attention_flow


class FaceCentricInteraction(nn.Module):
    """用人脸特征引导视觉和音频分支，再让两路特征互相查询。"""

    def __init__(self, dim=512, headnum=4, dropout=0.2):
        super().__init__()
        self.dim = dim
        self.output_dim = dim * 2
        self.face_to_visual = nn.MultiheadAttention(
            dim, headnum, dropout=dropout, batch_first=True
        )
        self.face_to_audio = nn.MultiheadAttention(
            dim, headnum, dropout=dropout, batch_first=True
        )
        self.audio_to_visual = nn.MultiheadAttention(
            dim, headnum, dropout=dropout, batch_first=True
        )
        self.visual_to_audio = nn.MultiheadAttention(
            dim, headnum, dropout=dropout, batch_first=True
        )

    def forward(self, audio, visual, face):
        if audio.shape != visual.shape or audio.shape != face.shape:
            raise ValueError("FCI inputs must share [B,T,D] shape")
        if audio.ndim != 3 or audio.shape[-1] != self.dim:
            raise ValueError(f"FCI inputs must have shape [B,T,{self.dim}]")

        # 人脸特征作为查询，分别从画面和音频中提取相关信息。
        guided_visual = visual + self.face_to_visual(
            face, visual, visual, need_weights=False
        )[0]
        guided_audio = audio + self.face_to_audio(
            face, audio, audio, need_weights=False
        )[0]

        # 两个分支互为查询，分别保留原有特征的残差连接。
        enhanced_visual = guided_visual + self.audio_to_visual(
            guided_audio, guided_visual, guided_visual, need_weights=False
        )[0]
        enhanced_audio = guided_audio + self.visual_to_audio(
            guided_visual, guided_audio, guided_audio, need_weights=False
        )[0]
        return torch.cat([enhanced_visual, enhanced_audio], dim=-1)


class FSD(nn.Module):
    """先建模每种模态的时间关系，再通过三组交叉注意力融合视觉、音频与人脸特征。"""

    def __init__(self, dim=512, headnum=4, layernum=8, dropout=0.2):
        super().__init__()
        self.dim = dim
        self.headnum = headnum
        self.layernum = layernum
        self.dropout = dropout

        # 三种模态各有 512 个输入通道，分别投影到统一维度。
        self.d_a = 512
        self.d_v = 512
        self.d_i = 512

        self.align_a = nn.Linear(self.d_a, dim, bias=False)
        self.align_v = nn.Linear(self.d_v, dim, bias=False)
        self.align_f = nn.Linear(self.d_i, dim, bias=False)

        # 三路时序编码器各自学习参数。
        self.transformer_v = TransformerEncoder(dim, headnum, layernum, dropout)
        self.transformer_a = TransformerEncoder(dim, headnum, layernum, dropout)
        self.transformer_f = TransformerEncoder(dim, headnum, layernum, dropout)

        # 依次计算视觉与音频、视觉与人脸、音频与人脸的交叉注意力。
        self.cross_attn_va = nn.MultiheadAttention(dim, headnum, dropout=dropout)
        self.cross_attn_vf = nn.MultiheadAttention(dim, headnum, dropout=dropout)
        self.cross_attn_af = nn.MultiheadAttention(dim, headnum, dropout=dropout)

        # 各分支将自己的时序特征和跨模态信息拼接，再压缩回原通道数。
        self.distill_v = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        self.distill_a = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        self.distill_f = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )

        # 合并三个分支的特征，为每个时间步生成一个融合向量。
        self.fusion = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, a_fea, v_fea, f_fea):
        """输入三组 [B,T,512] 的特征，返回融合特征 Z_mix，形状为 [B,T,dim]。"""
        # 将时间维移到最前面，得到注意力层需要的 [T,B,dim]。
        a_fea = self.align_a(a_fea).permute(1, 0, 2)
        v_fea = self.align_v(v_fea).permute(1, 0, 2)
        f_fea = self.align_f(f_fea).permute(1, 0, 2)

        # 同一模态提供查询、键和值，分别得到时序特征 Z_v_s、Z_a_s 和 Z_f_s。
        visual_context = self.transformer_v(v_fea, v_fea, v_fea)
        audio_context = self.transformer_a(a_fea, a_fea, a_fea)
        face_context = self.transformer_f(f_fea, f_fea, f_fea)

        # Z_va、Z_vf、Z_af 的首个下标表示查询来源，第二个表示键和值的来源。
        visual_from_audio, _ = self.cross_attn_va(
            visual_context, audio_context, audio_context, need_weights=False
        )
        visual_from_face, _ = self.cross_attn_vf(
            visual_context, face_context, face_context, need_weights=False
        )
        audio_from_face, _ = self.cross_attn_af(
            audio_context, face_context, face_context, need_weights=False
        )

        # 每个分支取与自己相关的两组交叉注意力结果的均值，再与自身的时序特征拼接。
        enriched_visual = self.distill_v(torch.cat(
            [visual_context, (visual_from_audio + visual_from_face) / 2], dim=-1
        ))
        enriched_audio = self.distill_a(torch.cat(
            [audio_context, (visual_from_audio + audio_from_face) / 2], dim=-1
        ))
        enriched_face = self.distill_f(torch.cat(
            [face_context, (visual_from_face + audio_from_face) / 2], dim=-1
        ))

        _num_steps, _batch_size, _channels = enriched_visual.shape
        combined_features = torch.cat([enriched_visual, enriched_audio, enriched_face], dim=-1)
        fused_features = self.fusion(combined_features).permute(1, 0, 2)
        return fused_features
