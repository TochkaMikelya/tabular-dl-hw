"""Kumo Medium tensor core. One unpadded table.

Checkpoint names mirror NVIDIA's SDM; the computation uses only PyTorch.
"""

import torch
from torch import nn
import math
import torch.nn.functional as F

def groups(columns, device=None):
    indices = []
    for i in range(columns):
        indices.append(torch.tensor([i, (i + 1) % columns, (i + 3) % columns], device=device))
    return torch.stack(indices, dim=0).to(device=device)
    # raise NotImplementedError("TODO: groups")


class Cells(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.num_freq = nn.Parameter(torch.randn(3, 32))
        self.cat_freq = nn.Parameter(torch.randn(3, 32))
        self.num_lin, self.cat_lin = nn.Linear(64, d), nn.Linear(64, d)
        self.nan_lin = nn.Linear(3, d, bias=False)

    def forward(self, x, n, cat, mean=None):
        r, f = x.shape
        xcopy = x.clone()
        cur_groups = groups(f, device=x.device)

        notnan_x = torch.isnan(x).to(x.dtype)
        if mean is None:
            mean = x[:n].nanmean(0).nan_to_num()
        for ff in range(f):
            bad = torch.isnan(x[:, ff])
            xcopy[bad, ff] = mean[ff]

        cols = []
        for index in range(f):
            sum = 0
            for rhs in range(3):
                cur_col = cur_groups[index, rhs]
                x_col = xcopy[:, cur_col][:, None]
                if cat[cur_col]:
                    phi = x_col * self.cat_freq[rhs]
                    out_h = self.cat_lin(torch.cat([torch.sin(phi), torch.cos(phi)], dim=1))
                else:
                    phi = x_col * self.num_freq[rhs]
                    out_h = self.num_lin(torch.cat([torch.sin(phi), torch.cos(phi)], dim=1))
                sum += out_h
            cols.append(sum + self.nan_lin(notnan_x[:, cur_groups[index]]))
        return torch.stack(cols, dim=1)
        # raise NotImplementedError("TODO: forward")


class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("inv_freq", 100000 ** (-torch.arange(0, width, 2) / width))

    def forward(self, x):
        len, w = x.shape[-2], x.shape[-1]
        out = []
        for index in range(len):
            radian = index * self.inv_freq
            cur = torch.cat([
                x[..., index, :w//2] * torch.cos(radian) - x[..., index, w//2:] * torch.sin(radian),
                x[..., index, :w//2] * torch.sin(radian) + x[..., index, w//2:] * torch.cos(radian),
            ], dim=-1)
            # print("cur shapeL: ", cur.shape)
            out.append(cur)
        return torch.stack(out, dim=-2)
        # raise NotImplementedError("TODO: forward")


class Block(nn.Module):
    def __init__(self, d, heads, scale, rotary=False):
        super().__init__()
        self.h = heads
        self.query_norm, self.key_value_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        a = self.attn = nn.Module()
        a.qkv_lin, a.out_lin = nn.Linear(d, 3 * d), nn.Linear(d, d)
        for name in ("query_transform", "key_transform"):
            ops = [Rotary(d // heads)] if rotary else []
            setattr(
                a,
                name,
                nn.Sequential(
                    *ops, nn.RMSNorm(d // heads, eps=1e-6, elementwise_affine=False)
                ),
            )
        a.sdpa = nn.Module()
        if scale:
            s = a.sdpa.query_scaling = nn.Module()
            s.head_scale = nn.Parameter(torch.rand(heads))
            if rotary:
                s.gate = nn.Sequential(
                    nn.Linear(d // heads, 64), nn.GELU(), nn.Linear(64, d // heads)
                )
        self.mlp = nn.Sequential(
            nn.RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, memory, kv_heads=None):
        W = self.attn.qkv_lin.weight
        b = self.attn.qkv_lin.bias

        def split(heads):
            head_dim = heads.shape[-1] // self.h
            heads = heads.split(head_dim, dim=-1)
            return torch.stack(heads, dim=-3)
        def merge(heads):
            return torch.cat(heads.unbind(dim=-3), dim=-1)
        
        sz = x.shape[-1]
        W_q = W[:sz]
        W_k = W[sz:2*sz]
        W_v = W[2*sz:]
        b_q = b[:sz]
        b_k = b[sz:2*sz]
        b_v = b[2*sz:]

        qq = self.query_norm(x)
        # print("qq shape: ", qq.shape)
        out = self.key_value_norm(memory)

        QQ = split(F.linear(qq, W_q, b_q))
        KK = split(F.linear(out, W_k, b_k))
        VV = split(F.linear(out, W_v, b_v))

        QQ = self.attn.query_transform(QQ)

        if kv_heads:
            mean_len = self.h // kv_heads
            get_part = torch.arange(self.h) // mean_len
            get_part = get_part.to(KK.device)
            # print("get_part shape: ", get_part.shape)
            KK = self.attn.key_transform(
                KK[..., :kv_heads, :, :]
            )[..., get_part, :, :]
            # print("KK shapeL: ", KK.shape)
            VV = VV[..., :kv_heads, :, :][..., get_part, :, :]
            # print("VV shape: ", VV.shape)
        else:
            KK = self.attn.key_transform(KK)

        n = KK.shape[-2]

        if hasattr(self.attn.sdpa, "query_scaling"):
            scale = self.attn.sdpa.query_scaling
            head_scale = scale.head_scale[:, None, None]

            if hasattr(scale, "gate"):
                gg = 1 + torch.tanh(scale.gate(QQ))
                QQ = QQ * gg

            QQ = QQ * head_scale
            QQ = QQ * math.log(n)

        attn_out = F.scaled_dot_product_attention(QQ, KK, VV)
        # print("attn_out shape: ", attn_out.shape)
        attn_out = merge(attn_out)
        attn_out = self.attn.out_lin(attn_out)

        x = x + attn_out
        mlp_out = self.mlp(x)

        x = x + mlp_out
        return x

        # raise NotImplementedError("TODO: forward")


class Induced(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(d, d) * 0.02)
        self.inducing_block = Block(d, heads=4, scale=True)
        self.output_block = Block(d, heads=4, scale=False)

    def forward(self, columns, n):
        sz = columns.shape[0]
        pp = torch.stack([self.inducing_points] * sz, dim=0) 
        # размер => (sz, d, d)
        cc = columns[:, :n]
        ss = self.inducing_block(pp, cc)
        out = self.output_block(columns, ss)
        # print("out shape: ", out.shape)
        return out
        # raise NotImplementedError("TODO: forward")


class KumoMedium(nn.Module):
    def __init__(self, classification=False):
        super().__init__()
        r = self.row_embedding = nn.Module()
        i = self.icl_block = nn.Module()
        width, depth = 256, 6
        for mod, d in ((r, width), (i, 512)):
            if classification:
                mod.y_emb = nn.Embedding(10, d)
            else:
                mod.y_lin = nn.Linear(1, d, bias=False)
            mod.norm = nn.RMSNorm(d)

        # this is encoder
        r.cell_embedding = Cells(width)
        r.readout_token = nn.Parameter(torch.randn(4, width) * 0.02)
        r.col_blocks = nn.ModuleList(Induced(width) for _ in range(depth))
        r.row_blocks = nn.ModuleList(
            Block(width, heads=4, scale=True, rotary=True) for _ in range(depth)
        )

        # this is the ICL transformer
        self.row_project = nn.Linear(1024, 512)
        i.layers = nn.ModuleList(Block(512, 8, True) for _ in range(24))
        i.head = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 10 if classification else 999),
        )

    def encoder(self, x, y, categorical):
        subparts = self.row_embedding.cell_embedding(
            x, 
            len(y), 
            categorical
        )
        row = self.row_embedding
        if y.dtype == torch.long:
            yy = row.y_emb(y)
        else:
            yy = row.y_lin(y[:, None])

        subparts = torch.cat([
            subparts[:len(y)] + yy[:, None], 
            subparts[len(y):]
            ]
        ,dim=0)  

        out = torch.stack([row.readout_token] * x.shape[0], dim=0)

        n = len(y)

        for index in range(5):
            cols = subparts.transpose(0, 1)
            cols = row.col_blocks[index](cols, n)
            subparts = cols.transpose(0, 1)
            # print("subparts shape: ", subparts.shape)
            tokens = torch.cat([out, subparts], dim=1)
            tokens = row.row_blocks[index](tokens, tokens)

            out = tokens[:, :4]
            subparts = tokens[:, 4:]

        cols = subparts.transpose(0, 1)
        cols = row.col_blocks[5](cols, n)
        subparts = cols.transpose(0, 1)
        # print("subparts shape: ", subparts.shape)
        tokens = torch.cat([out, subparts], dim=1)
        out = row.row_blocks[5](out, tokens)
        # print("out shape: ", out.shape)
        out = row.norm(out)
        out = out.flatten(1)
        out = self.row_project(out)
        return out
        # raise NotImplementedError("TODO: encoder")

    def icl(self, rows, y):
        model = self.icl_block

        split = y.size(0)
        context, query = rows.split([split, rows.size(0) - split], dim=0)

        if y.dtype == torch.long:
            labels = model.y_emb(y)
        else:
            labels = model.y_lin(y.unsqueeze(1))

        context = context + labels

        layers = model.layers
        for layer in layers[:-1]:
            query = layer(query, context, kv_heads=2)
            context = layer(context, context)

        query = layers[-1](query, context, kv_heads=2)

        result = model.head(model.norm(query))
        return result
        # raise NotImplementedError("TODO: icl")

    def forward(self, x, y, categorical):
        return self.icl(self.encoder(x, y, categorical), y)

    @classmethod
    def load(cls, path, classification=False, device="cpu"):
        with torch.device("meta"):
            model = cls(classification)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()
