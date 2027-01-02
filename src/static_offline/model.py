"""SASRec and BERT4Rec with shared catalog scoring and separate objectives."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class Backbone(nn.Module):
    def __init__(self, config, items):
        super().__init__()
        self.items = items
        self.max_len = config.max_len
        self.bidirectional = config.backbone == "BERT4Rec"
        self.mask_id = items + 1 if self.bidirectional else None
        self.mask_prob = config.mask_prob
        dim = config.hiddenSize
        self.item = nn.Embedding(items + 1 + int(self.bidirectional), dim, padding_idx=0)
        self.position = nn.Embedding(self.max_len + 1, dim)
        self.dropout = nn.Dropout(config.dropout_local)
        layer = nn.TransformerEncoderLayer(dim, config.n_heads, dim * 4, config.dropout_local,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.n_layers, norm=nn.LayerNorm(dim),
                                              enable_nested_tensor=False)
        with torch.no_grad():
            for param in self.parameters():
                if param.ndim > 1:
                    nn.init.xavier_normal_(param)
            self.item.weight[1:] = F.normalize(self.item.weight[1:], dim=1)
            self.item.weight[0].zero_()

    def forward(self, tokens):
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        hidden = self.dropout(self.item(tokens) + self.position(positions))
        causal = None if self.bidirectional else positions[:, None] < positions[None, :]
        return self.encoder(hidden, mask=causal, src_key_padding_mask=tokens.eq(0))

    def compute_scores(self, hidden):
        scores = F.linear(hidden, self.item.weight[:self.items + 1])
        scores[..., 0] = -torch.inf
        return scores

    def pad(self, sequences):
        return pad_sequence([torch.as_tensor(s, dtype=torch.long) for s in sequences],
                            batch_first=True).to(self.item.weight.device)

    def train_batch(self, sequences):
        if self.bidirectional:
            x = self.pad([s[-self.max_len:] for s in sequences])
            valid = x.ne(0)
            mask = (torch.rand_like(x, dtype=torch.float) < self.mask_prob) & valid
            # At least one masked target per nonempty sequence.
            last = valid.sum(1) - 1
            missing = ~mask.any(1)
            mask[missing, last[missing]] = True
            labels = x[mask]
            inputs = x.masked_fill(mask, self.mask_id)
        else:
            x = self.pad([s[-self.max_len - 1:] for s in sequences])
            inputs = x[:, :-1]
            mask = x[:, 1:].ne(0)
            labels = x[:, 1:][mask]

        hidden = self(inputs)[mask]
        # Avoid a [batch, length, catalog] tensor on large catalogs.
        # Accumulate head gradients first so the encoder is backpropagated only once.
        leaf = hidden.detach().requires_grad_(True)
        total = hidden.new_zeros(())
        for start in range(0, len(labels), 128):
            end = start + 128
            logits = self.compute_scores(leaf[start:end])
            loss = F.cross_entropy(logits, labels[start:end], reduction='sum') / len(labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            total += loss.detach()
        hidden.backward(leaf.grad)
        return total.item()

    @torch.no_grad()
    def predict(self, histories):
        self.eval()
        suffix = [self.mask_id] if self.bidirectional else []
        inputs = self.pad([list(h[-self.max_len:]) + suffix for h in histories])
        final = inputs.ne(0).sum(1) - 1
        hidden = self(inputs)[torch.arange(len(inputs), device=inputs.device), final]
        return self.compute_scores(hidden)
