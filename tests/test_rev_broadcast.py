"""Tests for causal_edge.rev_broadcast (tariff broadcast)."""
import numpy as np
import pytest

from causal_edge.model import Params
from causal_edge import rev_broadcast as rb, channel


def test_airtime_matches_semtech_reference_values():
    # SF7, 125 kHz, CR4/5, 8 preamble, explicit header, CRC on, 10 B -> 41.2 ms
    assert rb.lora_airtime(7, 10, crc=True) == pytest.approx(0.0412, abs=1e-4)
    # SF12, 64 B PHY payload with CRC, LDRO on -> 2.793 s
    assert rb.lora_airtime(12, 64, crc=True) == pytest.approx(2.7935, abs=2e-3)


def test_airtime_monotone_in_sf_and_payload():
    t = [rb.lora_airtime(sf, 17) for sf in range(7, 13)]
    assert all(a < b for a, b in zip(t, t[1:]))
    assert rb.lora_airtime(9, 30) > rb.lora_airtime(9, 17)


def test_duty_cycle_helpers():
    t = 1.0
    assert rb.min_off_time(t, 0.01) == pytest.approx(99.0)
    assert rb.budget_share(3, t, 0.01, 3600) == pytest.approx(3 / 36)
    assert rb.elapsed_for_repetitions(3, t, 0.01) == pytest.approx(201.0)
    assert rb.class_a_share(20, 1, t, 0.01, 3600) == pytest.approx(20 / 36)


def test_lora_distribution_reproduces_published_means():
    base = Params()
    A = rb.lora_distribution(base, scenarios=((300.0, 12),), K=3, draws=400)
    s = channel.sweep_repetitions(base, ((300.0, 12),), K=3, draws=400)
    np.testing.assert_allclose(A["r300sf12_lora_mean"], s["r300sf12_lora"])
    np.testing.assert_allclose(A["r300sf12_iid_mean"], s["r300sf12_iid"])
    # R <= 1 with R = 1 iff optimum, so P(opt) <= mean R
    assert np.all(A["r300sf12_lora_p_opt"] <= A["r300sf12_lora_mean"] + 1e-12)


def test_stale_high_price_underadmits_then_recovers():
    base = Params()
    B = rb.stale_tariff(base, changes={"w_x0.5": {"w": 0.5e9}}, lora=((300.0, 12),),
                        K=3, draws=50)
    info = B["info"]["w_x0.5"]
    assert info["n_dag_new"] == 2 and info["p_new"] == pytest.approx(0.20)
    assert info["n_all_stale"] == 0 and info["R_all_stale"] < 0
    assert B["w_x0.5_r300sf12_lora_stale_mean"][0] < 0
    assert B["w_x0.5_r300sf12_lora_stale_mean"][3] > 0.9


def test_stale_price_inside_new_plateau_is_harmless():
    B = rb.stale_tariff(Params(), changes={"FS_x0.5": {"F_S": 5.0e9}},
                        lora=((300.0, 12),), K=2, draws=20)
    assert B["info"]["FS_x0.5"]["old_price_inside_new_interval"]
    assert B["FS_x0.5_r300sf12_lora_stale_mean"][0] == pytest.approx(1.0)


def test_erasure_harm_reproduces_published_harm_column():
    E = rb.erasure_harm(Params(), qs=[0.0, 0.3, 1.0], draws=20, seed=22)
    assert rb.harm_summary(E[0.0])["p_neg"] == 0.0
    assert rb.harm_summary(E[1.0])["p_neg"] == 0.0
    s = rb.harm_summary(E[0.3])
    assert s["dW_min"] <= 0.0 and s["draws"] == 20
