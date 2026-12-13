"""PLE Embeddings and their TabPack integration."""

import torch
from tabpackage.nn import BufferPack, NumericalFeatureEmbeddingsPack, ParameterPack


def piecewise_linear_encoding(x, w, b, single_bin_mask):
    """[..., B, F] -> [..., B, F, T]. Keep extrapolating tails (both for a single bin)."""
    x = x[..., None]
    w = w[..., None, :, :]
    b = b[..., None, :, :]
    # map_with_linear = w*x + b # CUDA oom
    map_with_linear = torch.addcmul(b, w, x)

    row1 = map_with_linear[..., :1]
    row1 = row1.clamp_max(1)

    row1_to_last = map_with_linear[..., 1:-1]
    row1_to_last = row1_to_last.clamp(0, 1)

    row_last = map_with_linear[..., -1:]
    mask = single_bin_mask[..., None, :, None] # (k, 1, f, 1)
    row_last = torch.where(mask, row_last, row_last.clamp_min(0))
    del map_with_linear
    encoding = torch.cat([
        row1,
        row1_to_last,
        row_last
    ], dim=-1)
    return encoding
    # raise NotImplementedError("TODO: piecewise_linear_encoding")


def encoding_coefficients(bin_edges, max_bins):
    """Prepare fixed interval coefficients from one 1-D edge tensor per feature.

    Return w and b of shape (n_features, max_bins) and a boolean
    single-bin mask of shape (n_features,). Store the last interval at -1.
    """
    F = len(bin_edges)
    W = torch.zeros((F, max_bins),dtype=bin_edges[0].dtype)
    b = torch.zeros((F, max_bins),dtype=bin_edges[0].dtype)
    single = torch.zeros(F, dtype=torch.bool)

    for index_feat, cur_feat in enumerate(bin_edges):
        left_bounds = cur_feat[:-1]
        right_bounds = cur_feat[1:]
        delta = right_bounds - left_bounds
        W_cur = 1 / (delta)
        b_cur = -left_bounds / (delta)
        replace_size = left_bounds.shape[0]
        W[index_feat, :replace_size - 1] = W_cur[:replace_size - 1]
        b[index_feat, :replace_size - 1] = b_cur[:replace_size - 1]
        W[index_feat, -1] = W_cur[-1]
        b[index_feat, -1] = b_cur[-1]
        if replace_size == 1:
            single[index_feat] = True

    return W, b, single


class PiecewiseLinearEmbeddingsPack(NumericalFeatureEmbeddingsPack):
    def __init__(
        self,
        n_features,
        d_embedding,
        *,
        max_d_embedding=None,
        pack_size,
        bin_edges,
        max_bins,
    ):
        super().__init__(pack_size=pack_size)
        if isinstance(d_embedding, int):
            if max_d_embedding is not None and max_d_embedding != d_embedding:
                raise ValueError("max_d_embedding must equal a shared embedding width")
            d_embedding = [d_embedding] * pack_size
        if max_d_embedding is None:
            max_d_embedding = max(d_embedding)
        if len(d_embedding) != pack_size or not all(
            0 < d <= max_d_embedding for d in d_embedding
        ):
            raise ValueError(
                "Expected one positive embedding width per member within max_d_embedding"
            )

        # For each model, compute coefficients from its list bin_edges
        # Stack w, b and single_bin_mask in model order and register as BufferPack.
        # Initialize linear_weight, linear_bias, encoding_weight (ParameterPack)
        # and output_mask (BufferPack). Shapes and initialization: README, part 2.

        self.n_features = n_features
        self.d_embedding = d_embedding
        self.max_d_embedding = max_d_embedding
        self.pack_size_ = pack_size
        self.bin_edges = bin_edges
        self.max_bins = max_bins

        w_encoding_coeffs = []
        b_encoding_coeffs = []
        mask_encoding_coeffs = []

        for index in range(self.pack_size_):
            cur_coeffs = encoding_coefficients(self.bin_edges[index], max_bins)
            #(w, b, mask)
            w_encoding_coeffs.append(cur_coeffs[0])
            b_encoding_coeffs.append(cur_coeffs[1])
            mask_encoding_coeffs.append(cur_coeffs[2])

        w_encoding_coeffs = torch.stack(w_encoding_coeffs)
        b_encoding_coeffs = torch.stack(b_encoding_coeffs)
        mask_encoding_coeffs = torch.stack(mask_encoding_coeffs)
        
        # print("w shapes:: ", w_encoding_coeffs.shape)
        # print("b_shapes:: ", b_encoding_coeffs.shape)
        # print("mask shapes:: ", mask_encoding_coeffs.shape)

        self.w = BufferPack(w_encoding_coeffs)
        self.b = BufferPack(b_encoding_coeffs)
        self.single_bin_mask = BufferPack(mask_encoding_coeffs)

        d_emb = torch.tensor(d_embedding, dtype=torch.float32)[:, None] # (K, 1)
        mask = torch.zeros(self.pack_size_, self.max_d_embedding, dtype=torch.bool)

        for index, d_index in enumerate(self.d_embedding):
            mask[index, : d_index] = True
        self.output_mask = BufferPack(mask)

        K = self.pack_size_
        F = self.n_features
        T = self.max_bins
        D = self.max_d_embedding

        max_min = 1.0 / d_emb.sqrt()
        max_min = max_min.reshape(-1, 1, 1)

        linear_weight = torch.empty(K, F, D).uniform_(-1, 1) * max_min
        linear_bias = torch.empty(K, F, D).uniform_(-1, 1) * max_min
        self.linear_weight = ParameterPack(linear_weight)
        self.linear_bias = ParameterPack(linear_bias)

        self.encoding_weight = ParameterPack(torch.zeros(K, F, T, D))

        # raise NotImplementedError("TODO: initialize PiecewiseLinearEmbeddingsPack")

    @property
    def pack_size(self):
        return self.linear_bias.shape[0]

    def get_output_shape(self) -> torch.Size:
        """Shape of one object: (n_features, max_d_embedding)."""
        return torch.Size(self.linear_bias.shape[1:])

    def forward(self, x, pack_idx=None):
        # Add the raw-value embedding and the encoding correction, then mask output channels.
        w = self.w
        b = self.b
        single_bin_mask = self.single_bin_mask
        linear_weight = self.linear_weight
        linear_bias = self.linear_bias
        encoding_weight = self.encoding_weight
        output_mask = self.output_mask

        if pack_idx is not None:
            w = w[pack_idx]
            b = b[pack_idx]
            single_bin_mask = single_bin_mask[pack_idx]
            linear_weight = linear_weight[pack_idx]
            linear_bias = linear_bias[pack_idx]
            encoding_weight = encoding_weight[pack_idx]
            output_mask = output_mask[pack_idx]

        e_x = piecewise_linear_encoding(x, w, b, single_bin_mask)

        lin = x[..., None] * linear_weight[:, None] + linear_bias[:, None]

        # (K, B, F, T, D) => (K, B, F, D)
        # enc_out = (e_x[..., None] * encoding_weight[:, None]).sum(dim=-2) # => CUDA out of memory
        e_x = e_x.permute(0, 2, 1, 3)
        
        enc_out = e_x @ encoding_weight
        del e_x
        enc_out = enc_out.permute(0, 2, 1, 3)

        # (K,B,F,D)
        z = (lin + enc_out) * output_mask[:, None, None, :]
        # print("z shape: ", z.shape)
        return z
        # raise NotImplementedError("TODO: forwad")
