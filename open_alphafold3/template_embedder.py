import torch
import torch.nn as nn
from open_alphafold3.pairformer import PairFormer


class TemplateEmbedder(nn.Module):
    def __init__(
        self,
        dim: int = None,
        depth: int = 2,
        seq_len: int = None,
        heads: int = 64,
        dim_head: int = 64,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        global_column_attn: bool = False,
        c: int = 64,
        Ntemplates: int = 1,
        *args,
        **kwargs,
    ):
        super(TemplateEmbedder, self).__init__()
        # Define layers used in the embedding
        self.layer_norm_z = nn.LayerNorm(c)
        self.layer_norm_v = nn.LayerNorm(c)
        self.linear_no_bias_z = nn.Linear(c, c, bias=False)
        self.linear_no_bias_a = nn.Linear(c, c, bias=False)
        self.pairformer = PairFormer(
            dim=dim,
            seq_len=seq_len,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            depth=depth,
            *args,
            **kwargs,
        )
        self.relu = nn.ReLU()
        self.final_linear = nn.Linear(c, c, bias=False)

    def forward(self, f, zij, Ntemplates):
        # Step 1-3: Compute various masks and concatenate
        pass
