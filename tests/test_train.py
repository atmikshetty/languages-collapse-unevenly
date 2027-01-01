import numpy as np

from collapse.config import TrainCfg
from collapse.train import lr_at, pack, train
from tests.fakes import tiny_model


def test_pack_masks_prefix():
    docs = [(np.arange(10, dtype=np.uint32) + 3, 4), (np.arange(6, dtype=np.uint32) + 3, 0)]
    x, y = pack(docs, 8, np.random.default_rng(0))
    assert x.shape == (2, 8)
    assert (y == -100).sum() == 4


def test_lr_schedule():
    cfg = TrainCfg(lr=1.0, warmup_frac=0.1, min_lr_frac=0.1)
    assert lr_at(0, 100, cfg) == 0.1
    assert abs(lr_at(10, 100, cfg) - 1.0) < 1e-9
    assert abs(lr_at(99, 100, cfg) - 0.1) < 0.01


def test_train_reduces_loss_on_cpu():
    pattern = np.array([5, 6, 7, 8] * 32, dtype=np.uint32)
    docs = [(pattern.copy(), 0) for _ in range(400)]
    model = tiny_model()
    cfg = TrainCfg(lr=3e-3, seq_len=64, global_batch_tokens=64 * 8, micro_batch=4, warmup_frac=0.05)
    out = train(model, docs, cfg, seed=0, device="cpu", log=lambda *_: None)
    assert out["final_loss"] < out["first_loss"] * 0.5


def test_chunked_nll_matches_full_logits():
    import torch

    from collapse import losses

    torch.manual_seed(0)
    model = tiny_model().eval()
    x = torch.randint(3, 500, (2, 40))
    y = x.clone()
    y[0, :5] = -100
    old = losses.CHUNK_TOKENS
    losses.CHUNK_TOKENS = 7  # force several chunks
    try:
        h = losses.hidden_states(model, x)
        got = losses.token_nll(model, h[:, :-1], y[:, 1:], grad=False)
    finally:
        losses.CHUNK_TOKENS = old
    ref = torch.nn.functional.cross_entropy(model(input_ids=x).logits[:, :-1].reshape(-1, 512), y[:, 1:].reshape(-1),
                                            ignore_index=-100, reduction="none").view(2, -1)
    assert torch.allclose(got, ref, atol=1e-5)
