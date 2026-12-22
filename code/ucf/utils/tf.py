import torch
import torch.nn.functional as F
from torch import nn
from collections import OrderedDict

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_window: int):
        super().__init__()

        self.attn_window = attn_window
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor = None):
        padding_mask = padding_mask.to(dtype=x.dtype, device=x.device) if padding_mask is not None else None
        #attn_mask = self.build_attention_mask(x)
        attn_mask = None
        return self.attn(x, x, x, need_weights=False, attn_mask=attn_mask, key_padding_mask=padding_mask)[0]

    def build_attention_mask(self, x):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(x.shape[1], x.shape[1])
        half_window = int(self.attn_window / 2)
        mask.fill_(float('-inf'))
        for i in range(x.shape[1]):
            if i < half_window:
                mask[i, 0: i] = 0
            else:
                mask[i, i - half_window: i] = 0
            if i + half_window + 1 > x.shape[1]:
                mask[i, i: x.shape[1]] = 0
            else:
                mask[i, i: i + half_window + 1] = 0

        return mask.to(x.device)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor = None):
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return x
    
class DistanceAttention(nn.Module):
    def __init__(self, dim, heads, dropout=0.):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = int(dim / heads)
        self.proj_q = nn.Linear(dim, dim)
        self.proj_k = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)
        self.proj_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, q, k, v, padding_mask, enable_proj: bool = True):
        nbatchs = q.size(0)
        if enable_proj is True:
            q = self.proj_q(q)
            k = self.proj_k(k)
            v = self.proj_v(v)
        q, k, v = [x.view(nbatchs, -1, self.heads, self.head_dim).transpose(1, 2) for x in (q, k, v)]
        out, attn = self.attention(v, padding_mask, self.dropout)
        out = out.transpose(1, 2).contiguous().view(nbatchs, -1, self.head_dim * self.heads)
        if enable_proj is True:
            out = self.proj_out(out)
        return out, attn

    def attention(self, v, padding_mask=None, dropout=None):
        batch, heads, length, dim = v.size()
        tmp_ones = torch.ones(length).cuda()
        tmp_n = torch.linspace(1, length, length).cuda()
        tg_tmp = torch.abs(tmp_n * tmp_ones - tmp_n.view(-1,1))
        if padding_mask is not None:
            padding_mask = padding_mask.unsqueeze(1).repeat([1, length, 1]).cuda()
            tg_tmp = -tg_tmp + padding_mask
        else:
            tg_tmp = -tg_tmp.unsqueeze(0).repeat([batch, 1, 1])
        attn = (tg_tmp / torch.exp(torch.tensor(1.))).softmax(dim=-1)
        attn = attn.unsqueeze(1).repeat([1, heads, 1, 1])
        if dropout is not None:
           attn = dropout(attn)

        return torch.matmul(attn, v), attn


if __name__ == '__main__':
    model = nn.MultiheadAttention(512, 8)
    print(model)
