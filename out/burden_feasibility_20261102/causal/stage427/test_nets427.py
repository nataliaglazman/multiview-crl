"""The two made-up networks of test427.py, for test_share427.py."""
from types import SimpleNamespace

import warm


def network(units=512, edge=64):
    model = SimpleNamespace(encoder=None, encoder_v1=None)
    warm.ae_arm(model, 42, 2, edge, units, True)
    warm.cut_residual_channel(model)
    return model.encoder, model.encoder_v1
