import numpy as np
import pandas as pd

from casmi.ranker.gate import _log_softmax_by_query, fit_mixture, gate_table, mixture_scores, query_starts


def test_mixture_normalizes_and_follows_the_gate():
    starts = query_starts(np.array([0, 0, 0, 1, 1, 2]))
    assert starts.tolist() == [0, 3, 5, 6]
    s = np.array([1.0, 2.0, 3.0, 0.5, 0.5, 7.0])
    for scores in (_log_softmax_by_query(s, starts), mixture_scores(s, -s, np.array([0.9, 0.5, 0.1]), starts, 1.0, 1.0, 0.0)):
        assert np.allclose([np.exp(scores[a:b]).sum() for a, b in zip(starts[:-1], starts[1:])], 1.0)
    high = mixture_scores(s, -s, np.array([0.99, 0.5, 0.5]), starts, 1.0, 1.0, 0.0)
    low = mixture_scores(s, -s, np.array([0.01, 0.5, 0.5]), starts, 1.0, 1.0, 0.0)
    assert np.argmax(high[:3]) == 2 and np.argmax(low[:3]) == 0      # the gate picks the expert
    t_a, t_m, b = fit_mixture(s, -s, np.full(3, 0.5), starts, np.array([2, 3, 5]), np.ones(3), log=lambda m: None)
    assert b > 0                                                     # answers follow expert A: the bias moves toward it


def test_gate_table_reads_the_best_library_candidate():
    f = pd.DataFrame({"qidx": [5, 5, 5, 9], "in_lib": [1, 1, 0, 0], "lib_rank": [2, 1, 3, 1], "s_lib": [0.6, 0.8, 0.0, 0.0],
                      "fwd_rank": [1, 3, 2, 1], "g": [0.5, 0.2, 0.1, 0.0], "q_s_star": [0.8] * 3 + [0.1], "q_top_analog": 0.5,
                      "q_n_candidates": [3, 3, 3, 1], "q_n_spectra": 1, "q_tims": 1, "q_mass": 300.0})
    t = gate_table(f)
    assert t.index.tolist() == [5, 9] and t.n_in_lib.tolist() == [2, 0]
    assert np.isclose(t.loc[5, "top_lib_s_lib"], 0.8) and t.loc[5, "top_lib_fwd_rank"] == 3 and np.isclose(t.loc[5, "lib_12_gap"], 0.2)
    assert np.isnan(t.loc[9, "top_lib_s_lib"])
