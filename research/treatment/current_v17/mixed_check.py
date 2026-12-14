"""Replay the first balanced update. Stop on a support set without a row alignment."""

from types import MethodType

import torch

from balance import SEEDS, balanced_batches, build, collisions, synthetic


class MissingLabels(ValueError):
    pass


def attempt(seed):
    d = synthetic(1)
    labels, idx = next(balanced_batches(d, seed))
    assert len(labels) == 64 and labels.sum().item() == 32
    torch.random.default_generator.manual_seed(seed)
    trainer, g, critic = build(seed)

    def align(net, x):
        if len(x) % len(labels):
            raise MissingLabels(len(x))
        return labels.repeat(len(x) // len(labels))

    def provide(module, inputs):
        if len(inputs) == 1:
            return inputs[0], module.labels(inputs[0])

    g.labels = MethodType(align, g)
    critic.labels = MethodType(align, critic)
    g.register_forward_pre_hook(provide)
    try:
        trainer.step(torch.from_numpy(d.coord[idx]))
    except MissingLabels as exc:
        return exc.args[0]
    raise AssertionError("Check the strategy again. The expected mismatch was absent.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in SEEDS:
        tag, n, conflicts = collisions(seed)[1]
        rows = attempt(seed)
        assert tag == "generator" and rows == n and conflicts > 0
        print(seed, "sampled", 64, "unique", n, "both labels", conflicts)
