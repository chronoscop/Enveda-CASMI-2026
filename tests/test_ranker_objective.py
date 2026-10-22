import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_m3 import PARAMS, XENDCG, xendcg_setup  # noqa: E402


def test_xendcg_setup_scales_answers_and_clips_steps():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    label = np.zeros(40, int)
    label[::10] = 1
    train = lgb.Dataset(x, label=label, group=[10, 10, 10, 10])
    dev = lgb.Dataset(x[:20], label=label[:20], group=[10, 10], reference=train)
    params = dict(PARAMS, objective="rank_xendcg", num_threads=1)
    xendcg_setup(params, train, dev)
    assert np.array_equal(np.asarray(train.get_label()), label * XENDCG["answer_label"])
    assert params["max_delta_step"] == XENDCG["max_delta_step"]
    model = lgb.train(params, train, num_boost_round=5, valid_sets=[dev])
    assert np.isfinite(model.predict(x)).all()
