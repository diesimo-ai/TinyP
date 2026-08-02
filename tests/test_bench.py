import torch
import torch.nn as nn

from bench import compare, profile_model


def _model():
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Flatten(),
                         nn.Linear(8 * 4 * 4, 10))


def test_profile_reports_every_metric():
    stats = profile_model(_model(), torch.randn(1, 3, 4, 4), device="cpu",
                          n_warmup=2, n_test=5)
    assert set(stats) >= {"sparsity", "params", "size_dense_mib",
                          "size_nonzero_mib", "macs", "latency_ms"}
    assert stats["params"] > 0 and stats["macs"] > 0 and stats["latency_ms"] > 0


def test_nonzero_size_drops_after_masking_but_dense_size_does_not():
    """The honest accounting: masking compresses, but never accelerates."""
    model = _model()
    dummy = torch.randn(1, 3, 4, 4)
    before = profile_model(model, dummy, device="cpu", n_warmup=2, n_test=5)
    with torch.no_grad():
        model[0].weight.zero_()
    after = profile_model(model, dummy, device="cpu", n_warmup=2, n_test=5)

    assert after["size_dense_mib"] == before["size_dense_mib"]
    assert after["size_nonzero_mib"] < before["size_nonzero_mib"]
    assert after["macs"] == before["macs"]


def test_compare_renders_a_table_with_both_size_rows():
    stats = profile_model(_model(), torch.randn(1, 3, 4, 4), device="cpu",
                          n_warmup=2, n_test=5)
    table = compare(stats, stats)
    assert "Size (dense)" in table and "Size (nonzero)" in table
    assert "Original" in table and "Pruned" in table


def test_compare_omits_accuracy_when_not_measured():
    stats = profile_model(_model(), torch.randn(1, 3, 4, 4), device="cpu",
                          n_warmup=2, n_test=5)
    assert "Accuracy" not in compare(stats, stats)
