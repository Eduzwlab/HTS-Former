import torch
from torch import nn
import numpy as np
import torch.nn.functional as F

class SINCOS(nn.Module):
    def __init__(self,embed_dim=512):
        super(SINCOS, self).__init__()
        self.embed_dim = embed_dim
        self.pos_embed = self.get_2d_sincos_pos_embed(embed_dim, 8)
    def get_1d_sincos_pos_embed_from_grid(self,embed_dim, pos):
        """
        embed_dim: output dimension for each position
        pos: a list of positions to be encoded: size (M,)
        out: (M, D)
        """
        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=np.float)
        omega /= embed_dim / 2.
        omega = 1. / 10000**omega  # (D/2,)

        pos = pos.reshape(-1)  # (M,)
        out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

        emb_sin = np.sin(out) # (M, D/2)
        emb_cos = np.cos(out) # (M, D/2)

        emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
        return emb

    def get_2d_sincos_pos_embed_from_grid(self,embed_dim, grid):
        assert embed_dim % 2 == 0

        # use half of dimensions to encode grid_h
        emb_h = self.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
        emb_w = self.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

        emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
        return emb

    def get_2d_sincos_pos_embed(self,embed_dim, grid_size, cls_token=False):
        """
        grid_size: int of the grid height and width
        return:
        pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
        """
        grid_h = np.arange(grid_size, dtype=np.float32)
        grid_w = np.arange(grid_size, dtype=np.float32)
        grid = np.meshgrid(grid_w, grid_h)  # here w goes first
        grid = np.stack(grid, axis=0)

        grid = grid.reshape([2, 1, grid_size, grid_size])
        pos_embed = self.get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
        if cls_token:
            pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
        return pos_embed

    def forward(self, x):
        B,H,W,C = x.shape
        pos_embed = torch.from_numpy(self.pos_embed).float().to(x.device)
        x = x + pos_embed.unsqueeze(1).unsqueeze(1).repeat(1,H,W,1)
        return x

class CATA(nn.Module):
    """Cross-Attention Guided Tile Anchoring (CATA).

    mode='replicate': tiles are placed on a compact square grid in their input (raster-scan) order, and the
                      grid is completed with copies of the first tiles (and with zeros below 7 x 7). This is
                      the implementation of HTS-Former.
    mode='zeromask' : the same compact grid, completed with zeros. Padded positions are masked in the
                      criss-cross attention and reset to zero after the convolutions.
    mode='coord'    : each tile is placed at its position in the WSI on the bounding-box grid. Empty positions
                      are treated as in 'zeromask'. Only the tiles are returned, in their input order.
    cc_softmax='query': softmax over dimension 1 of the [B, H, W, H + W] score tensor, that is, across the
                      query positions of the same column. This is the normalization of HTS-Former.
    cc_softmax='key'  : softmax over the H + W positions of the criss-cross path of each query.
    All modes have the same parameters.
    """
    def __init__(self, in_dim, dim=512, k=7, conv_1d=False, bias=True, mode='replicate', coord_step=512, cc_softmax='query'):
        super(CATA, self).__init__()
        assert mode in ('replicate', 'zeromask', 'coord'), mode
        assert cc_softmax in ('query', 'key'), cc_softmax
        self.mode = mode
        self.coord_step = coord_step
        self.sm_dim = 1 if cc_softmax == 'query' else 3
        self.chanel_in = in_dim
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.query_conv1 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv1 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv1 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma1 = nn.Parameter(torch.zeros(1))

        self.proj = nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim, bias=bias) if not conv_1d else \
            nn.Conv2d(dim, dim, (k, 1), 1, (k // 2, 0), groups=dim, bias=bias)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim, bias=bias) if not conv_1d else \
            nn.Conv2d(dim, dim, (5, 1), 1, (5 // 2, 0), groups=dim, bias=bias)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim, bias=bias) if not conv_1d else \
            nn.Conv2d(dim, dim, (3, 1), 1, (3 // 2, 0), groups=dim, bias=bias)

    def _build_grid(self, x, coords=None):
        """Returns the feature map [B, C, H, W], the mask of tile positions [B, H, W] (None for 'replicate'),
        the flattened positions of the tiles in input order (None for 'replicate'), and the number of
        padded positions to remove (for 'replicate')."""
        B, N, C = x.shape
        if self.mode == 'replicate':
            H = W = int(np.ceil(np.sqrt(N)))
            add_length = H * W - N
            x1 = torch.cat([x, x[:, :add_length, :]], dim=1)
            if H < 7:
                H, W = 7, 7
                zero_pad = H * W - (N + add_length)
                x1 = torch.cat([x1, torch.zeros((B, zero_pad, C), device=x1.device, dtype=x1.dtype)], dim=1)
                add_length += zero_pad
            cnn_feat = x1.transpose(1, 2).reshape(B, C, H, W)
            return cnn_feat, None, None, add_length

        if self.mode == 'zeromask':
            H = W = max(int(np.ceil(np.sqrt(N))), 7)
            x1 = torch.cat([x, x.new_zeros((B, H * W - N, C))], dim=1)
            valid_idx = torch.arange(N, device=x.device)
        else:
            assert coords is not None, "mode='coord' requires the tile coordinates"
            assert B == 1, "mode='coord' requires batch_size=1"
            assert coords.shape[1] == N, 'number of coordinates (%d) differs from number of tiles (%d)' % (coords.shape[1], N)
            c = coords[0].long()
            c = c - c.min(dim=0, keepdim=True).values
            step = self.coord_step
            if step <= 0:  # infer the tile step of this slide as the greatest common divisor of the offsets
                d = c[c > 0]
                step = int(np.gcd.reduce(d.cpu().numpy())) if d.numel() > 0 else 1
            assert bool((c % step == 0).all()), 'coordinates are not multiples of coord_step=%d' % step
            col = torch.div(c[:, 0], step, rounding_mode='floor')
            row = torch.div(c[:, 1], step, rounding_mode='floor')
            H, W = int(row.max().item()) + 1, int(col.max().item()) + 1
            valid_idx = row * W + col
            assert valid_idx.unique().numel() == N, 'two tiles fall on the same grid position'
            x1 = x.new_zeros((B, H * W, C))
            x1[:, valid_idx] = x

        mask = torch.zeros((B, H * W), dtype=torch.bool, device=x.device)
        mask[:, valid_idx] = True
        cnn_feat = x1.transpose(1, 2).reshape(B, C, H, W)
        return cnn_feat, mask.view(B, H, W), valid_idx, 0

    def _attention(self, energy, mask):
        if mask is None:
            return F.softmax(energy, self.sm_dim)
        return cc_masked_softmax(energy, mask, self.sm_dim)

    def forward(self, x, coords=None):
        cnn_feat, mask, valid_idx, add_length = self._build_grid(x, coords)
        m = mask.unsqueeze(1).to(cnn_feat.dtype) if mask is not None else None

        # first criss-cross attention block
        energy = ca_weight(self.query_conv(cnn_feat), self.key_conv(cnn_feat))
        out = ca_map(self._attention(energy, mask), self.value_conv(cnn_feat))
        out = self.gamma * out + cnn_feat

        # multi-scale depthwise convolutions
        cnn_feat1 = self.proj(cnn_feat) + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        out = out + cnn_feat1
        if m is not None:  # convolutions produce non-zero values at empty positions
            out = out * m

        # second criss-cross attention block
        energy1 = ca_weight(self.query_conv1(out), self.key_conv1(out))
        out1 = ca_map(self._attention(energy1, mask), self.value_conv1(out))
        out1 = self.gamma1 * out1 + out

        out2 = out1.flatten(2).transpose(1, 2)
        if mask is None:
            if add_length > 0:
                out2 = out2[:, :-add_length, :]
        else:
            out2 = out2[:, valid_idx, :]
        return out2


def cc_masked_softmax(energy, mask, dim):
    """Softmax of criss-cross scores [B, H, W, H + W] in which grid positions without a tile (mask False)
    receive no weight. Entry [b, i, w, j] is the score of query (i, w) and key (j, w) for j < H, and of
    query (i, w) and key (i, j - H) for j >= H."""
    b, h, w = mask.shape
    key_valid = torch.cat([mask.transpose(1, 2).unsqueeze(1).expand(b, h, w, h),
                           mask.unsqueeze(2).expand(b, h, w, w)], dim=3)
    valid = key_valid & mask.unsqueeze(-1)
    energy = energy.masked_fill(~valid, torch.finfo(energy.dtype).min)
    return F.softmax(energy, dim) * valid.to(energy.dtype)


def ca_weight(proj_query, proj_key):
    [b, c, h, w] = proj_query.shape
    proj_query_H = proj_query.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h).permute(0, 2, 1)
    proj_query_W = proj_query.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w).permute(0, 2, 1)
    proj_key_H = proj_key.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h)
    proj_key_W = proj_key.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w)
    energy_H = torch.bmm(proj_query_H, proj_key_H).view(b, w, h, h).permute(0, 2, 1, 3)
    energy_W = torch.bmm(proj_query_W, proj_key_W).view(b, h, w, w)
    concate = torch.cat([energy_H, energy_W], 3)

    return concate


def ca_map(attention, proj_value):
    [b, c, h, w] = proj_value.shape
    proj_value_H = proj_value.permute(0, 3, 1, 2).contiguous().view(b * w, -1, h)
    proj_value_W = proj_value.permute(0, 2, 1, 3).contiguous().view(b * h, -1, w)
    att_H = attention[:, :, :, 0:h].permute(0, 2, 1, 3).contiguous().view(b * w, h, h)
    att_W = attention[:, :, :, h:h + w].contiguous().view(b * h, w, w)
    out_H = torch.bmm(proj_value_H, att_H.permute(0, 2, 1)).view(b, w, -1, h).permute(0, 2, 3, 1)
    out_W = torch.bmm(proj_value_W, att_W.permute(0, 2, 1)).view(b, h, -1, w).permute(0, 2, 1, 3)
    out = out_H + out_W
    return out


