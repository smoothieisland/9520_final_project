import pytest
import torch

from model import SEQUENCE, SharedCNN, SharedLSTM, make_model


@pytest.mark.parametrize("name", SEQUENCE)
def test_sequence_models_map_days_by_stocks_to_one_forecast_each(name):
    torch.manual_seed(0)
    m = make_model(name, 100, out_scale=2.0, out_shift=-3.0)
    x = torch.randn(4, 7, 100)
    assert m(x).shape == (4, 7)


@pytest.mark.parametrize("name", SEQUENCE)
def test_the_mask_only_skips_ineligible_stocks(name):
    torch.manual_seed(0)
    m = make_model(name, 100, out_scale=2.0, out_shift=-3.0)
    x = torch.randn(3, 5, 100)
    mask = torch.rand(3, 5) > 0.4
    full, masked = m(x), m(x, mask)
    torch.testing.assert_close(masked[mask], full[mask])
    assert (masked[~mask] == -3.0).all()  # out_shift + out_scale * 0


@pytest.mark.parametrize("name", SEQUENCE)
def test_a_stock_forecast_depends_only_on_its_own_lags(name):
    torch.manual_seed(0)
    m = make_model(name, 100)
    x = torch.randn(1, 4, 100)
    y = x.clone()
    y[0, 2] += 1.0
    out_x, out_y = m(x), m(y)
    keep = torch.tensor([True, True, False, True])
    torch.testing.assert_close(out_x[0, keep], out_y[0, keep])
    assert out_x[0, 2] != out_y[0, 2]


def test_cnn_matches_the_paper_shapes():
    m = SharedCNN(100)
    convs = [l for l in m.conv if isinstance(l, torch.nn.Conv1d)]
    assert [c.out_channels for c in convs] == [64, 128, 256]
    assert all(c.kernel_size == (8,) and c.padding == (1,) for c in convs)
    z = torch.randn(2, 1, 100)
    lengths = []
    for layer in m.conv:
        z = layer(z)
        if isinstance(layer, torch.nn.Conv1d):
            lengths.append(z.shape[-1])
    assert lengths == [95, 90, 85] and z.shape == (2, 256, 16)
    assert [l.out_features for l in m.head if isinstance(l, torch.nn.Linear)] == [512, 256, 1]


def test_lstm_matches_the_paper_initialization():
    m = SharedLSTM(100)
    assert [l.hidden_size for l in m.lstms] == [256, 256]
    for lstm in m.lstms:
        h = lstm.hidden_size
        for name, w in lstm.named_parameters():
            if "bias" in name:
                assert (w[h:2 * h] == 1).all() and (w[:h] == 0).all() and (w[2 * h:] == 0).all()
            if "weight_hh" in name:  # orthogonal blocks: W'W = I for the stacked (4h x h) matrix
                torch.testing.assert_close(w.T @ w, torch.eye(h), atol=1e-4, rtol=0)
    assert [l.out_features for l in m.head if isinstance(l, torch.nn.Linear)] == [512, 256, 1]
