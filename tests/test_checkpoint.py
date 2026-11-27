import copy

import numpy as np
import torch

from src.experiment import CONFIG, make_training_data, train


def _short_cfg(epochs=300):
    cfg = copy.deepcopy(CONFIG)
    cfg["training"]["max_epochs"] = epochs
    return cfg


def _std_mse(pricer, K, T, C):
    """Training MSE in standardised units, as used by the selection rule."""
    pred = pricer.predict(K, T)
    return float(np.mean(((pred - C) / pricer.y_scaler.std) ** 2))


def test_selected_checkpoint_is_lowest_training_loss():
    K, T, C = make_training_data(CONFIG)
    selected, final, hist, best, final_loss = train(K, T, C, _short_cfg())
    assert hist.size == 300
    assert best["epoch"] == int(np.argmin(hist)) + 1          # earliest minimum
    assert best["loss"] == hist.min()
    # the stored weights reproduce the recorded minimum loss
    assert np.isclose(_std_mse(selected, K, T, C), best["loss"], rtol=1e-10)
    assert np.isclose(_std_mse(final, K, T, C), final_loss, rtol=1e-10)


def test_selection_uses_a_snapshot_not_a_live_reference():
    K, T, C = make_training_data(CONFIG)
    selected, final, hist, best, _ = train(K, T, C, _short_cfg())
    if best["epoch"] <= hist.size:  # the final model has had further updates
        w_sel = selected.model.state_dict()["net.0.weight"]
        w_fin = final.model.state_dict()["net.0.weight"]
        assert not torch.equal(w_sel, w_fin)


def test_training_is_deterministic():
    K, T, C = make_training_data(CONFIG)
    a = train(K, T, C, _short_cfg(200))
    b = train(K, T, C, _short_cfg(200))
    np.testing.assert_array_equal(a[2], b[2])
    assert a[3]["epoch"] == b[3]["epoch"]
