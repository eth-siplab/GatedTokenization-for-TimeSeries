import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Encoder, EncoderLayer, ListPatchEmbedding, MedformerLayer


class Model(nn.Module):
    """
    Minimal Medformer classification implementation adapted from:
    https://github.com/DL4mHealth/Medformer
    """

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.pred_len = int(configs.pred_len)
        self.output_attention = bool(configs.output_attention)
        self.enc_in = int(configs.enc_in)
        self.single_channel = bool(configs.single_channel)

        patch_len_list = [int(x) for x in str(configs.patch_len_list).split(",") if str(x).strip()]
        stride_list = patch_len_list
        seq_len = int(configs.seq_len)
        patch_num_list = [int((seq_len - p) / s + 2) for p, s in zip(patch_len_list, stride_list)]
        augmentations = [x.strip() for x in str(configs.augmentations).split(",") if x.strip()]
        if not augmentations:
            augmentations = ["none"]

        self.enc_embedding = ListPatchEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.seq_len,
            patch_len_list,
            stride_list,
            configs.dropout,
            augmentations,
            configs.single_channel,
        )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    MedformerLayer(
                        len(patch_len_list),
                        configs.d_model,
                        configs.n_heads,
                        configs.dropout,
                        configs.output_attention,
                        configs.no_inter_attn,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(int(configs.e_layers))
            ],
            norm_layer=torch.nn.LayerNorm(int(configs.d_model)),
        )

        if self.task_name != "classification":
            raise NotImplementedError("This vendored Medformer integration only supports classification.")

        self.act = F.gelu
        self.dropout = nn.Dropout(float(configs.dropout))
        proj_in = int(configs.d_model) * len(patch_num_list) * (1 if not self.single_channel else int(configs.enc_in))
        self.projection = nn.Linear(proj_in, int(configs.num_class))
        self.n_classes = int(configs.num_class)

    def classification(self, x_enc, x_mark_enc=None):
        enc_out = self.enc_embedding(x_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        if self.single_channel:
            enc_out = torch.reshape(enc_out, (-1, self.enc_in, *enc_out.shape[-2:]))

        output = self.act(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        return self.projection(output)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.classification(x_enc, x_mark_enc)

