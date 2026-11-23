from adaptive_robot.config import ModelConfig, SHMSConfig
from adaptive_robot.optim.shms import SHMSOptimizer


def test_shms_is_deterministic_and_returns_valid_params():
    space = ModelConfig().as_search_space()

    def evaluator(params):
        return (params["ltc_units"] - 32) ** 2 / 1000 + abs(params["lr"] - 0.003)

    first = SHMSOptimizer(space, evaluator, SHMSConfig(seed=11)).optimize()
    second = SHMSOptimizer(space, evaluator, SHMSConfig(seed=11)).optimize()
    assert first.best_params == second.best_params
    assert abs(first.best_score - second.best_score) < 1e-12
    assert first.best_params["ltc_units"] in space["ltc_units"]
    assert first.best_params["dense1"] in space["dense1"]
    assert 1e-4 <= first.best_params["lr"] <= 5e-3
    assert len(first.history) == SHMSConfig().iterations + 1
    assert first.evaluations >= SHMSConfig().num_snails
