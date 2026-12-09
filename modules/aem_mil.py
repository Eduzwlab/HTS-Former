"""
AEM_MIL - Attention Entropy Maximization Multiple Instance Learning
Reference: Attention Entropy Maximization for Multiple Instance Learning based Whole Slide Image Classification

Key idea: a gated attention-pooling MIL model whose training loss adds an entropy regularizer that
maximizes the entropy of the attention weights, so that attention is not concentrated on a few tiles:

    loss = cross_entropy(logits, label) - lambda_entropy * entropy(A)

Usage in the training loop
    logits, entropy = model(bag, return_entropy=True)
    loss = criterion(logits, label) - model.lambda_entropy * entropy
    # equivalently: loss = criterion(logits, label) + model.entropy_loss(entropy)

At test time call model(bag), which returns the logits only. The entropy of the last forward pass is also
stored in model.last_entropy, so code that only calls model(bag) can still read it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class AttentionEntropyMaximization(nn.Module):
    """Gated attention; optionally returns the entropy of the attention weights."""

    def __init__(self, L=512, D=128, K=1, temperature=1.0):
        super().__init__()
        self.L = L
        self.D = D
        self.K = K
        self.temperature = temperature
        self.attention_V = nn.Sequential(nn.Linear(L, D), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(L, D), nn.Sigmoid())
        self.attention_weights = nn.Linear(D, K)

    def forward(self, x, return_entropy=False):
        """
        x: (N, L) tile features
        returns A: (K, N) attention weights, and the mean entropy over the K heads if return_entropy
        """
        A = self.attention_weights(self.attention_V(x) * self.attention_U(x))  # (N, K)
        A = torch.transpose(A, 0, 1)                                             # (K, N)
        A = F.softmax(A / self.temperature, dim=1)
        if return_entropy:
            entropy = -torch.sum(A * torch.log(A + 1e-8), dim=1).mean()
            return A, entropy
        return A


class AEM_MIL(nn.Module):
    """Attention Entropy Maximization MIL."""

    def __init__(self, L=512, D=128, num_classes=2, dropout=0.1, act=nn.ReLU(), in_dim=512, temperature=1.0,
                 lambda_entropy=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.L = L
        self.D = D
        self.K = 1
        self.temperature = temperature
        self.lambda_entropy = lambda_entropy          # weight of the entropy regularizer
        self.last_entropy = None

        self.feature = nn.Sequential(nn.Linear(in_dim, self.L), act)
        if dropout:
            self.feature.add_module('dropout', nn.Dropout(dropout))
        self.attention = AttentionEntropyMaximization(L=self.L, D=self.D, K=self.K, temperature=temperature)
        self.classifier = nn.Sequential(nn.Linear(self.L * self.K, self.num_classes))

        self.apply(initialize_weights)

    def entropy_loss(self, entropy):
        """Term added to the classification loss: minimizing it maximizes the attention entropy."""
        return -self.lambda_entropy * entropy

    def forward(self, x, return_WSI_attn=False, return_WSI_feature=False, return_entropy=False):
        """
        x: (N, in_dim) or (1, N, in_dim) tile features
        returns logits (1, num_classes); with return_entropy=True returns (logits, entropy)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
        feature = self.feature(x).squeeze(0)                                    # (N, L)

        A, entropy = self.attention(feature, return_entropy=True)                # (K, N), scalar
        self.last_entropy = entropy

        M = torch.mm(A, feature)                                                  # (K, L)
        logits = self.classifier(M)                                               # (K, num_classes)

        if return_entropy:
            return logits, entropy
        return logits
