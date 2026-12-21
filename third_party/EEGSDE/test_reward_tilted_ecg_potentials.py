"""Deterministic smoke checks for the matched Reward-SMC ECG potentials."""

import torch

import run_reward_tilted_ecg_multi as ecg
import run_reward_tilted_rcpt_pilot as pilot


def main() -> None:
    order = 6
    family = "legendre"
    error = torch.tensor(
        [[-1.25, 0.70], [0.20, -0.45]], dtype=torch.float64,
        requires_grad=True,
    )
    variance = torch.ones(error.shape[0], 1, 1, dtype=error.dtype)
    values = ecg._scalar_potentials(variance, error, order, family, 48)
    gates = [
        pilot.reward_error_gates(error[:, reward], order, family)
        for reward in range(error.shape[1])
    ]
    worst = 0.0
    column = 0
    for degree in range(order):
        for reward in range(error.shape[1]):
            derivative = torch.autograd.grad(
                values[:, column].sum(), error, retain_graph=True
            )[0][:, reward]
            expected = -error[:, reward] * gates[reward][degree]
            worst = max(worst, float(torch.max(torch.abs(derivative - expected))))
            column += 1
    if worst > 2e-7:
        raise RuntimeError(f"potential derivative mismatch: {worst:.3e}")
    print(f"reward ECG potential derivative smoke passed; max error={worst:.3e}")


if __name__ == "__main__":
    main()
