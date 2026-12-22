# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution,DistanceAdj
from utils.tf import TransformerBlock, DistanceAttention

class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)

class LightweightTransformerEncoder(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads=4, ff_dim=128, num_layers=2):
        super(LightweightTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=input_dim, nhead=num_heads, dim_feedforward=ff_dim)
            for _ in range(num_layers)
        ])
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.linear(x)

class EventModulatedDecayAttention(torch.nn.Module):
    def __init__(self, lambda_decay=1.0, eps=1e-6):
        super().__init__()
        self.lambda_decay = lambda_decay
        self.eps = eps

    def forward(self, feat, t, rho, lengths):
        """
        feat: Tensor of shape (B, T, D)       # batch, time, feature dim
        t:    Tensor of shape (B, T)          # time stamp for each frame
        rho:  Tensor of shape (B, T)          # event density for each frame
        """
        feat = feat.to(torch.float32)
        t = t.to(torch.float32)
        rho = rho.to(torch.float32)
        lengths = lengths.to(torch.float32)

        B, T, D = feat.shape

        normalized_t = torch.zeros((B, T), device=feat.device)
        for b in range(B):
            length = lengths[b]
            normalized_t[b] = (t[b] / length) * 256

        t = normalized_t
        # 1. Expand time and rho to (B, T, T)
        t_i = t.unsqueeze(2)                  # (B, T, 1)
        t_j = t.unsqueeze(1)                  # (B, 1, T)
        rho_j = rho.unsqueeze(1)              # (B, 1, T)

        # 2. Compute event-modulated temporal distance
        dist = torch.abs(t_i - t_j) / (rho_j + self.eps)   # (B, T, T)

        # 3. Compute attention weights via decay
        weights = torch.exp(-self.lambda_decay * dist)     # (B, T, T)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + self.eps)  # softmax over j

        # 4. Weighted sum over temporal neighbors
        feat_out = torch.matmul(weights, feat)             # (B, T, D)

        return feat_out,weights



class CLIPVAD(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 device):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = 10 #prompt_prefix
        self.prompt_postfix = 10 #prompt_postfix
        self.device = device

        self.attention_layer = EventModulatedDecayAttention()

        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(visual_width / 2)

        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        # self.disAdj = DistanceAdj()
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()
        
        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        self.initialize_parameters()

        self.visual_mlp = nn.Sequential(
            nn.Linear(self.visual_width, self.visual_width),
            nn.ReLU(),
            nn.Linear(self.visual_width, self.visual_width)
        )

    def initialize_parameters(self):
        nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, padding_mask, lengths,dist):
        images = images.to(torch.float)
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)
        # disadj = self.disAdj(x.shape[0], x.shape[1])
        disadj = dist
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x

    def encode_textprompt(self, text):
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.text_prompt_embeddings(torch.arange(77).to(self.device)).unsqueeze(0).repeat([len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77).to(self.device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
            text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)

        return text_features

    def forward(self, visual, padding_mask, text, lengths, sampled_indices, sampled_probabilities):
        visual = visual.float()
        visual = self.visual_mlp(visual)
        align_feat = visual
        
        # visual_features = self.attention_layer(visual,sampled_indices,sampled_probabilities,lengths)
        feat_out, dist = self.attention_layer(visual,sampled_indices,sampled_probabilities,lengths)
        visual_features = self.encode_video(visual, padding_mask, lengths, dist)
        
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))
        
        text_features_ori = self.encode_textprompt(text)

        text_features = text_features_ori
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

        return align_feat, text_features_ori, logits1, logits2

class CLIPVAD_t(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 device):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device

        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        # self.attention_layer = EventModulatedDecayAttention()

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj()
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)
        disadj = self.disAdj(x.shape[0], x.shape[1])
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x

    def encode_textprompt(self, text):
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.text_prompt_embeddings(torch.arange(77).to(self.device)).unsqueeze(0).repeat([len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77).to(self.device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)
            text_embeddings[i, 0] = word_embedding[i, 0]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
            text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)

        return text_features

    def forward(self, visual, padding_mask, text, lengths):
        visual_features = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        text_features_ori = self.encode_textprompt(text)

        text_features = text_features_ori
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

        return text_features_ori, logits1, logits2

class TemporalTransformer(nn.Module):
    def __init__(self, visual_dim, visual_head):
        super().__init__()
        self.gelu = QuickGELU()
        self.ln_1 = LayerNorm(visual_dim)
        self.temporal = DistanceAttention(visual_dim, visual_head)
        self.ln_2 = LayerNorm(visual_dim)
        self.ffn = nn.Sequential(nn.Linear(visual_dim, visual_dim*4), self.gelu, nn.Linear(visual_dim*4, visual_dim))

    def forward(self, x, padding_mask):
        x = self.temporal(x, x, x, padding_mask)[0] + x
        x = self.ln_1(x)
        x = self.ffn(x) + x
        x = self.ln_2(x)

        return x
        
class ClipSTVAD(nn.Module):
    def __init__(self,
                 visual_dim: int,
                 visual_length: int,
                 visual_head: int,
                 text_prompt_len: int,
                 device):
        super().__init__()
        #gelu
        self.gelu = QuickGELU()
        self.a = nn.Parameter(torch.ones([1]))
        self.b = nn.Parameter(torch.ones([1]))
        #distance transformer
        self.tf1 = TemporalTransformer(visual_dim, visual_head)
        self.tf2 = TemporalTransformer(visual_dim, visual_head)
        #clas head
        self.clas1 = nn.Linear(visual_dim, 1)
        #text prompt
        assert text_prompt_len < 75
        self.text_prompt_len = text_prompt_len
        self.text_prompt_embeddings = nn.Embedding(self.text_prompt_len, visual_dim)
        #clip
        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.device = device
        
    @property
    def dtype(self):
        return self.clas1.weight.dtype

    def spatial_motion_select(self, st_visual, length):
        t, s, d = st_visual.shape
        fusion_features = torch.zeros([t, d], dtype=st_visual.dtype, device=st_visual.device)
        st_1 = st_visual[:length-2]
        st_2 = st_visual[1:length-1]
        st_3 = st_visual[2:length]
        st = 2 * st_2 - st_1 - st_3
        st_start = st_visual[0] - st_visual[1]
        st_end = st_visual[length-1] - st_visual[length-2]
        st = torch.cat([st_start.unsqueeze(0), st, st_end.unsqueeze(0)], dim=0)
        l2 = torch.norm(st, dim=-1)
        select_l2, select_idx = torch.topk(l2, k=12, dim=-1, largest=True)
        select_l2 = torch.nn.functional.softmax(select_l2, dim=-1)
        select_idx = torch.repeat_interleave(select_idx.unsqueeze(-1), d, dim=-1)
        select_stf = torch.gather(st_visual, dim=1, index=select_idx)
        fusion_features[0:length] = torch.matmul(select_l2.unsqueeze(1), select_stf).squeeze(1)
        #fusion_features[0:length] = select_stf.mean(dim=1)

        return fusion_features
    
    def spatial_motion_attn(self, st_visual, lengths):
        b, t, s ,d = st_visual.shape
        fusion_features = torch.zeros([b, t, d], dtype=st_visual.dtype, device=st_visual.device)
        for i in range(b):
            fusion_features[i] = self.spatial_motion_select(st_visual[i], lengths[i])
            #fusion_features[i] = st_visual[i].mean(dim=1)
        
        return fusion_features

    def text_prompt_encode(self, label_text):
        label_token = clip.tokenize(label_text).to(self.device)
        label_embedding = self.clipmodel.encode_token(label_token)
        label_embedding_new = label_embedding.clone()
        text_prompt_embeddings = self.text_prompt_embeddings(torch.arange(self.text_prompt_len).to(self.device))
        
        for i in range(len(label_text)):
            ind = torch.argmax(label_token[i])
            label_embedding_new[i, self.text_prompt_len + 1:self.text_prompt_len + ind + 1] = label_embedding[i, 1:ind + 1]
            label_embedding_new[i, 1:self.text_prompt_len + 1] = text_prompt_embeddings
            label_token[i, self.text_prompt_len + ind + 1] = label_token[i, ind]
            label_token[i, ind] = label_token[i, 0]
        
        text_features = self.clipmodel.encode_text(label_embedding_new, label_token)

        return text_features

    def visual_prompt(self, visual_features, text_features, logits, lengths):
        b = visual_features.shape[0]
        visual_prompt_features = torch.zeros(0).to(visual_features.device)
        for i in range(b):
            video_features = F.softmax(logits[i, 0:lengths[i]], dim=0) @ visual_features[i, 0:lengths[i]].detach()
            video_features = video_features / video_features.norm(dim=-1, keepdim=True)
            visual_prompt_feature = video_features + text_features
            visual_prompt_features = torch.cat([visual_prompt_features, visual_prompt_feature.unsqueeze(0)], dim=0)

        return visual_prompt_features

    def modal_alignment(self, visual_features, normal_text_features, anomaly_text_features):
        visual_features = visual_features / visual_features.norm(dim=-1, keepdim=True)
        #normal
        normal_text_features = normal_text_features / normal_text_features.norm(dim=-1, keepdim=True)
        normal_text_features = normal_text_features.mean(dim=0, keepdim=True)
        normal_text_logits = visual_features @ normal_text_features.t()
        #normal_text_logits = torch.topk(normal_text_logits, k=2, largest=True, dim=-1)[0].mean(dim=-1, keepdim=True)
        #anomaly
        anomaly_text_features = anomaly_text_features / anomaly_text_features.norm(dim=-1, keepdim=True)
        #anomaly_text_features = anomaly_text_features.mean(dim=0, keepdim=True)
        anomaly_text_logits = visual_features @ anomaly_text_features.t()
        #top_anomaly_logits = torch.topk(anomaly_text_logits, k=1, largest=True, dim=-1)[0]
        #concat
        text_logits = torch.cat([normal_text_logits, anomaly_text_logits], dim=-1)
        text_logits = F.softmax(text_logits / 0.01, dim=-1)
        text_features = torch.cat([normal_text_features, anomaly_text_features], dim=0)

        return text_logits, text_features

    def spatial_anomaly_detect(self, st2_visual, st5_visual, normal_texts, anomaly_texts):
        st5_features = st5_visual / st5_visual.norm(dim=-1, keepdim=True)
        st2_features = st2_visual / st2_visual.norm(dim=-1, keepdim=True)

        normal_idx = len(normal_texts)
        texts = normal_texts + anomaly_texts
        text_tokens = clip.tokenize(texts).to(st2_visual.device)
        text_features = self.clipmodel.encode_token(text_tokens)
        text_features = self.clipmodel.encode_text(text_features, text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        st2_logits = st2_features @ text_features.t() / 0.001
        st2_logits = st2_logits.softmax(dim=-1)
        st2_logits = torch.sum(st2_logits[:, :, normal_idx:], dim=-1)

        st5_logits = st5_features @ text_features.t() / 0.001
        st5_logits = st5_logits.softmax(dim=-1)
        st5_logits = torch.sum(st5_logits[:, :, normal_idx:], dim=-1)
    
        return st2_logits, st5_logits

    def spatial_anomaly_detect_prompt(self, st2_visual, st5_visual, normal_features, anomaly_features):
        st5_features = st5_visual / st5_visual.norm(dim=-1, keepdim=True)
        st2_features = st2_visual / st2_visual.norm(dim=-1, keepdim=True)

        normal_idx = normal_features.shape[0]
        text_features = torch.cat([normal_features, anomaly_features], dim=0)

        st2_logits = st2_features @ text_features.t() / 0.001
        st2_logits = st2_logits.softmax(dim=-1)
        st2_logits = torch.sum(st2_logits[:, :, normal_idx:], dim=-1)

        st5_logits = st5_features @ text_features.t() / 0.001
        st5_logits = st5_logits.softmax(dim=-1)
        st5_logits = torch.sum(st5_logits[:, :, normal_idx:], dim=-1)
    
        return st2_logits, st5_logits

    def forward(self, visual, st_visual, normal_text, anomaly_text, lengths, padding_mask, st_normal_texts, st_anomaly_texts, st5_visual, is_train: bool = False):
        visual = visual.type(self.dtype)
        st_visual = st_visual.type(self.dtype)
        #st feature fusion
        motion_fusion_features = self.spatial_motion_attn(st_visual, lengths)
        visual_features = visual + motion_fusion_features * self.a
        #dis-tf
        visual_features = self.tf1(visual_features, padding_mask)
        visual_features = self.tf2(visual_features, padding_mask)
        #clas head
        logits1 = torch.sigmoid(self.clas1(visual_features)).squeeze(-1)
        
        #text label
        visual_features = visual_features * self.b + visual
        normal_text_features = self.text_prompt_encode(normal_text).type(self.dtype)
        anomaly_text_features = self.text_prompt_encode(anomaly_text).type(self.dtype)
        #text alignment
        text_logits, text_features = self.modal_alignment(visual_features, normal_text_features, anomaly_text_features)

        if is_train == True:
            return logits1, text_logits, text_features
        
        else:
            st5_visual = st5_visual.type(self.dtype)
            #st2_logits, st5_logits = self.spatial_anomaly_detect(st_visual[0], st5_visual[0], st_normal_texts, st_anomaly_texts)
            st2_logits, st5_logits = self.spatial_anomaly_detect_prompt(st_visual[0], st5_visual[0], normal_text_features, anomaly_text_features)
            return logits1, text_logits, st2_logits, st5_logits

class SpatialVAD(nn.Module):
    def __init__(self,
                 text_prompt_len: int,
                 text_dim: int,
                 device):
        super().__init__()

        assert text_prompt_len < 75
        self.text_prompt_len = text_prompt_len
        self.text_prompt_embeddings = nn.Embedding(self.text_prompt_len, text_dim)
        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.device = device

    def text_prompt_encode(self, label_text):
        label_token = clip.tokenize(label_text).to(self.device)
        label_embedding = self.clipmodel.encode_token(label_token)
        label_embedding_new = label_embedding.clone()
        text_prompt_embeddings = self.text_prompt_embeddings(torch.arange(self.text_prompt_len).to(self.device))
        
        for i in range(len(label_text)):
            ind = torch.argmax(label_token[i])
            label_embedding_new[i, self.text_prompt_len + 1:self.text_prompt_len + ind + 1] = label_embedding[i, 1:ind + 1]
            label_embedding_new[i, 1:self.text_prompt_len + 1] = text_prompt_embeddings
            label_token[i, self.text_prompt_len + ind + 1] = label_token[i, ind]
            label_token[i, ind] = label_token[i, 0]
        
        text_features = self.clipmodel.encode_text(label_embedding_new, label_token)

        return text_features
    
    def spatial_anomaly_detect(self, st2_visual, st5_visual, normal_features, anomaly_features):
        #st5_features = st5_visual / st5_visual.norm(dim=-1, keepdim=True)
        st2_features = st2_visual / st2_visual.norm(dim=-1, keepdim=True)

        normal_idx = normal_features.shape[0]
        text_features = torch.cat([normal_features, anomaly_features], dim=0)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        st2_logits = st2_features @ text_features.t() / 0.01
        st2_logits = st2_logits.softmax(dim=-1)
        st2_logits = torch.sum(st2_logits[:, :, normal_idx:], dim=-1)

        #st5_logits = st5_features @ text_features.t() / 0.001
        #st5_logits = st5_logits.softmax(dim=-1)
        #st5_logits, st5_idx = torch.max(st5_logits, dim=-1)
    
        return st2_logits#, st5_logits

    def forward(self, st_visual, normal_texts, anomaly_texts):
        normal_features = self.text_prompt_encode(normal_texts).to(st_visual.dtype)
        anomaly_features = self.text_prompt_encode(anomaly_texts).to(st_visual.dtype)
        st_logits = self.spatial_anomaly_detect(st_visual, None, normal_features, anomaly_features)

        return st_logits
            
