import numpy as np
from causal_edge.model import Params
from causal_edge import madrl, baselines, game, rev_learning as rl


def test_summarize_basic():
    p = Params()
    s = np.full((2, 10), game.social_optimum(p))
    d = rl.summarize(s, p)
    assert d["p_n_dag"] == 1.0 and d["mean_gap"] == 0.0
    assert sum(d["hist_pooled"]) == 20 and d["n_seeds_all_at_n_dag"] == 2
    s2 = np.array([[2, 4] * 5])
    d2 = rl.summarize(s2, p)
    assert d2["mean_n"] == 3.0 and d2["mean_gap"] > 0   # concavity: spread costs


def test_return_policy_is_additive():
    p = Params()
    h0, f0 = baselines.train(p, "team", episodes=300, seed=3)
    h1, f1, pol = baselines.train(p, "team", episodes=300, seed=3, return_policy=True)
    assert np.array_equal(h0, h1) and f0 == f1 and pol["prob"].shape == (p.N,)
    h0, f0 = madrl.train_tabular(p, 0.0, episodes=300, seed=2)
    h1, f1, pol = madrl.train_tabular(p, 0.0, episodes=300, seed=2, return_policy=True)
    assert np.array_equal(h0, h1) and f0 == f1
    g = rl.greedy_rollout("tab", pol, p.N, episodes=20)
    assert g.shape == (20,) and g.max() <= p.N


def test_greedy_rollout_pg_and_dqn_map():
    prob = np.array([0.9, 0.2, 0.7])
    assert rl.greedy_rollout("pg", {"prob": prob}, 3, 5).tolist() == [2] * 5
    g = rl.greedy_rollout("dqn", {"map": np.array([1, 2, 3, 0]), "n_last": 0}, 3, 5)
    assert g.tolist() == [1, 2, 3, 0, 1]
