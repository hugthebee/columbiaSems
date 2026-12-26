import torch
from transformer import Transformer

model = Transformer(100, 100, d_model=64, num_heads=4, num_layers=2,
                    d_ff=128, max_seq_len=20, dropout=0.1)
model.eval()

src = torch.randint(3, 100, (2, 7))
src[:, -2:] = 0                                 # pad the last 2 source tokens
tgt = torch.randint(3, 100, (2, 5))
src_mask = (src != 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 7)

out = model(src, tgt, src_mask=src_mask, tgt_mask=src_mask)
print(out.shape)                    # expect torch.Size([2, 5, 100])
print(torch.isnan(out).any())       # expect tensor(False)

# causal check: changing the last target token must not affect earlier outputs
tgt2 = tgt.clone()
tgt2[:, -1] = (tgt2[:, -1] + 1) % 100
out2 = model(src, tgt2, src_mask=src_mask, tgt_mask=src_mask)
print(torch.allclose(out[:, :-1], out2[:, :-1]))  # expect True