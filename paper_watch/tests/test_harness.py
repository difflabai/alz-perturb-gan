"""CPU regression checks for the paper-watch harness."""
import numpy as np
from particlegan import get_recipe
import pytest
import torch

from paper_watch.alztest.harness import BATCH, ConditionalPGAN, TrainingSettings
from paper_watch.alztest.neuroko_duration import optimizer_rates


def test_export_restores_served_conditional_samples(tmp_path):
    from hashlib import sha256
    from importlib.metadata import version

    from paper_watch.alztest.neuroko_checkpoint import load_model
    from paper_watch.alztest.neuroko_tune import receipt_settings, save_checkpoint

    pytest.importorskip("particlegan._unified_v12")
    settings = TrainingSettings(prior_sigma=.15)
    model = ConditionalPGAN(3, 2, seed=4, learning_rate=.014, recipe_name="unified_v12", settings=settings)
    model.fit(np.random.default_rng(4).normal(size=(64, 3)), np.repeat([0, 1], 32), 2)
    expected = [model.sample(i, 16, seed=42) for i in (0, 1)]
    receipt = dict(recipe="unified_v12", seed=4, lr=.014, settings=receipt_settings(settings),
                   particlegan=version("particlegan"))
    path = tmp_path / "model.pt"
    checksum = save_checkpoint(path, model, {"scale": torch.ones(3)}, ["INT", "target"], receipt)
    assert checksum == sha256(path.read_bytes()).hexdigest()
    restored, checkpoint = load_model(path, "cpu")
    assert checkpoint["trainer"]["completed_steps"] == 2
    assert checkpoint["conditions"] == ["INT", "target"]
    for i, draws in enumerate(expected):
        np.testing.assert_array_equal(restored.sample(i, 16, seed=42), draws)


@pytest.mark.parametrize("use_recipe_defaults", (False, True))
def test_fit_keeps_condition_ids_and_uses_recipe_batch_size(monkeypatch, use_recipe_defaults):
    model = ConditionalPGAN(data_dim=2, n_cond=3, seed=7, use_recipe_defaults=use_recipe_defaults)
    expected_batch_size = BATCH
    if use_recipe_defaults:
        published = get_recipe("empf")
        assert model.trainer.recipe == published
        assert model.prior.num_particles == published.num_particles
        assert model.prior.z_dim == published.z_dim
        expected_batch_size = published.batch_size
    labels = np.repeat([0, 1, 2], [8, 33, BATCH])
    values = np.broadcast_to(labels[:, None], (len(labels), 2))
    seen = []

    def record(batch):
        expected = model.G.cond.argmax().item()
        assert model.D.cond.argmax().item() == expected
        assert batch.shape == (expected_batch_size, 2)
        assert (batch == expected).all()
        seen.append(expected)

    monkeypatch.setattr(model.trainer, "step", record)
    model.fit(values, labels, steps=4)

    assert sorted(seen) == [1, 1, 2, 2]


def test_fit_rejects_an_empty_set_of_supported_conditions():
    model = ConditionalPGAN(data_dim=2, n_cond=2)
    with pytest.raises(ValueError, match="at least 32 rows"):
        model.fit(np.zeros((5, 2)), np.zeros(5, dtype=int), steps=1)


def test_released_empf_trains_and_draws_on_cpu():
    model = ConditionalPGAN(data_dim=2, n_cond=2)
    labels = np.repeat([0, 1], BATCH)
    values = np.random.default_rng(0).normal(size=(len(labels), 2))
    model.fit(values, labels, steps=2)
    draws = model.sample(0, 8)
    assert draws.shape == (8, 2)
    assert np.isfinite(draws).all()


# ------------------------------------------------------------ metrics and inference

from scipy.stats import kstest  # noqa: E402

from paper_watch.alztest.data import adnc_group  # noqa: E402
from paper_watch.alztest.harness import (  # noqa: E402
    donor_bootstrap_ci,
    energy_distance,
    energy_distance_unbiased,
    grouped_permutations,
    pca_apply,
    pca_fit,
    pca_fit_transform,
    permutation_pvalue,
    standardize,
    standardize_apply,
    standardize_fit,
)


@pytest.mark.parametrize("m", [25, 80, 600])
def test_unbiased_energy_distance_is_near_zero_for_one_distribution(m):
    rng = np.random.default_rng(m)
    unbiased, biased = [], []
    for rep in range(100 if m < 600 else 40):
        model = rng.normal(size=(512, 30))
        donor = rng.normal(size=(m, 30))
        unbiased.append(energy_distance_unbiased(model, donor, seed=rep))
        biased.append(energy_distance(model, donor, seed=rep))
    # The U-statistic has expectation 0 whatever m is; the V-statistic
    # carries roughly E|X - X'| / m (about 7.7 / m in 30-d N(0, I)).
    assert abs(np.mean(unbiased)) < 0.02
    assert np.mean(biased) > 0.9 * 7.7 * (1 / m + 1 / 512) - 0.02


@pytest.mark.parametrize("m", [3, 8, 25])
def test_unbiased_energy_distance_with_unequal_small_n_heavy_tails(m):
    # Unequal sample sizes (300 vs m), heavy-tailed t(3) data and no
    # subsampling: the U-statistic is unbiased at any n >= 2, so the mean
    # over replicates sits within a few standard errors of 0, while the
    # V-statistic is far above it.
    rng = np.random.default_rng(100 + m)
    unbiased, biased = [], []
    for _ in range(200):
        a = rng.standard_t(3, size=(300, 5))
        b = rng.standard_t(3, size=(m, 5))
        unbiased.append(energy_distance_unbiased(a, b, max_n=None))
        biased.append(energy_distance(a, b, max_n=None))
    se = np.std(unbiased) / np.sqrt(len(unbiased))
    assert abs(np.mean(unbiased)) < 4 * se + 0.01
    assert np.mean(biased) > 10 * se + 0.1


def test_unbiased_energy_distance_does_not_track_donor_depth():
    # The bias the review found: same distribution, different cell counts.
    rng = np.random.default_rng(0)
    depths = np.repeat([25, 40, 80, 200, 600], 30)
    model = rng.normal(size=(512, 10))
    v = [energy_distance(model, rng.normal(size=(m, 10))) for m in depths]
    u = [energy_distance_unbiased(model, rng.normal(size=(m, 10))) for m in depths]
    from scipy.stats import spearmanr
    assert spearmanr(v, depths).statistic < -0.8
    assert abs(spearmanr(u, depths).statistic) < 0.3


def test_energy_distance_detects_a_shift_and_handles_max_n():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(300, 5))
    b = rng.normal(size=(300, 5)) + 1.0
    assert energy_distance_unbiased(a, b) > 0.5
    assert energy_distance_unbiased(a, b, max_n=None) == pytest.approx(
        energy_distance_unbiased(a, b, max_n=300))
    with pytest.raises(ValueError, match="at least two rows"):
        energy_distance_unbiased(a, b[:1])


def test_pca_fit_apply_round_trip():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 8)) @ rng.normal(size=(8, 8))
    projected, parts = pca_fit_transform(X, n_comp=8)
    np.testing.assert_allclose(pca_apply(X, parts), projected)
    mean, comps = pca_fit(X, n_comp=8)
    np.testing.assert_allclose(pca_apply(X, (mean, comps)) @ comps + mean, X, atol=1e-10)
    # A basis fit on training rows ignores held-out rows entirely.
    train = np.arange(40)
    held = X.copy()
    held[40:] += 100.0
    np.testing.assert_allclose(pca_fit(held[train], 3)[1], pca_fit(X[train], 3)[1])
    np.testing.assert_allclose(standardize_apply(X, standardize_fit(X)), standardize(X))


def _null_units(rng, n_donors=24):
    """Donor-level label, 2-4 units per donor, strong donor random effect."""
    label = rng.permutation(np.arange(n_donors) % 3 == 0).astype(int)
    effect = rng.normal(size=n_donors) * 2.0
    reps = rng.integers(2, 5, size=n_donors)
    donors = np.repeat(np.arange(n_donors), reps)
    score = effect[donors] + 0.3 * rng.normal(size=len(donors))
    return score, label[donors], donors


def _mean_difference(score):
    def stat(labels):
        return score[labels == 1].mean() - score[labels == 0].mean()
    return stat


def test_grouped_permutation_pvalue_is_uniform_under_the_null():
    rng = np.random.default_rng(3)
    grouped, per_unit = [], []
    for sim in range(500):
        score, labels, donors = _null_units(rng)
        stat = _mean_difference(score)
        grouped.append(permutation_pvalue(stat, labels, donors, n_perm=199, seed=sim)["p"])
        per_unit.append(permutation_pvalue(stat, labels, None, n_perm=199, seed=sim)["p"])
    grouped, per_unit = np.array(grouped), np.array(per_unit)
    assert kstest(grouped, "uniform").pvalue > 0.01
    assert 0.02 < np.mean(grouped <= 0.05) < 0.09
    # Permuting units separately breaks the donor pairing; with a donor
    # random effect the null is too narrow and small p-values are too common.
    assert np.mean(per_unit <= 0.05) > 0.12


def test_grouped_permutation_keeps_donor_records_together():
    labels = np.array([1, 1, 0, 0, 0, 1])
    donors = np.array(["a", "a", "b", "c", "c", "d"])
    for perm in grouped_permutations(labels, donors, n_perm=50, seed=0):
        assert perm[0] == perm[1] and perm[3] == perm[4]
        assert sorted(perm[[0, 2, 3, 5]]) == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="labels differ within a group"):
        next(grouped_permutations(np.arange(6), donors))


def test_grouped_permutation_with_per_region_labels():
    donors = np.array(["a", "a", "b", "b", "c", "d", "e"])
    region = np.array(["x", "y", "x", "y", "x", "x", "y"])
    target = np.array([10, 11, 20, 21, 30, 40, 51])
    seen = set()
    for perm in grouped_permutations(target, donors, within=region, n_perm=200, seed=1):
        # a, b share the {x, y} pattern; c, d share {x}; e is alone.
        assert {tuple(perm[:2]), tuple(perm[2:4])} == {(10, 11), (20, 21)}
        assert set(perm[4:6]) == {30, 40}
        assert perm[6] == 51
        seen.add(tuple(perm))
    assert len(seen) == 4
    with pytest.raises(ValueError, match="identify one unit"):
        next(grouped_permutations(target, donors, within=np.zeros(7)))


def test_within_region_grouped_permutation_is_calibrated():
    # LL-like layout: donors seen in AnG only, LEC only or both; a donor
    # random effect on both burden and deviation, plus a region offset.
    # Under this null the donor-block permutation within region patterns
    # is calibrated, and the unit-level permutation over-rejects.
    from scipy.stats import rankdata
    rng = np.random.default_rng(6)
    grouped, per_unit = [], []
    for sim in range(200):
        pattern = rng.choice(3, size=30)
        donor, region = [], []
        for d, k in enumerate(pattern):
            for r in (["AnG", "LEC"], ["AnG"], ["LEC"])[k]:
                donor.append(d)
                region.append(r)
        donor, region = np.array(donor), np.array(region)
        lec = (region == "LEC") * 1.0
        burden = 2 * rng.normal(size=30)[donor] + 0.3 * rng.normal(size=len(donor)) + lec
        dev = 2 * rng.normal(size=30)[donor] + 0.3 * rng.normal(size=len(donor)) + lec
        rank_dev = rankdata(dev)

        def stat(lab):
            return np.corrcoef(rank_dev, rankdata(lab))[0, 1]
        grouped.append(permutation_pvalue(stat, burden, donor, within=region,
                                          n_perm=99, seed=sim)["p"])
        per_unit.append(permutation_pvalue(stat, burden, None, n_perm=99, seed=sim)["p"])
    grouped, per_unit = np.array(grouped), np.array(per_unit)
    assert kstest(grouped, "uniform").pvalue > 0.01
    assert 0.01 < np.mean(grouped <= 0.05) < 0.10
    assert np.mean(per_unit <= 0.05) > 0.10


@pytest.mark.parametrize("invalid", [None, float("nan")])
def test_permutation_pvalue_refuses_an_undefined_observed_statistic(invalid):
    labels = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="not finite"):
        permutation_pvalue(lambda lab: invalid, labels, n_perm=10)
    # NaN null statistics count as hits (conservative), never as misses.
    calls = iter(range(100))

    def stat(lab):
        return 1.0 if next(calls) == 0 else float("nan")
    out = permutation_pvalue(stat, labels, n_perm=10)
    assert out["p"] == 1.0 and out["n_nonfinite_null"] == 10
    assert out["null_mean"] is None


def test_permutation_pvalue_detects_a_real_donor_effect():
    rng = np.random.default_rng(4)
    score, labels, donors = _null_units(rng, n_donors=40)
    score = score + 3.0 * labels
    out = permutation_pvalue(_mean_difference(score), labels, donors, n_perm=499)
    assert out["p"] < 0.01
    assert out["observed"] > out["null_q95"]


def test_donor_bootstrap_ci_covers_the_population_mean():
    rng = np.random.default_rng(5)
    covered = 0
    for sim in range(200):
        donors = np.repeat(np.arange(30), 2)
        score = rng.normal(size=30)[donors] + 0.1 * rng.normal(size=60)
        ci = donor_bootstrap_ci(lambda idx: score[idx].mean(), donors,
                                n_boot=400, seed=sim)
        covered += ci["lo"] <= 0.0 <= ci["hi"]
    # Nominal 95 %; percentile intervals at 30 donors run slightly short.
    assert 0.88 <= covered / 200 <= 0.99


def test_donor_bootstrap_drops_single_class_replicates():
    donors = np.array([0, 1, 2])
    labels = np.array([1, 0, 0])

    def stat(idx):
        return None if len(set(labels[idx])) < 2 else float(labels[idx].mean())

    ci = donor_bootstrap_ci(stat, donors, n_boot=200, seed=0)
    assert ci["n_valid"] < 200
    assert 0 < ci["lo"] <= ci["hi"] < 1


def test_adnc_mapping_is_explicit():
    groups = adnc_group(["Not AD", "Low", "Intermediate", "High"])
    assert list(groups) == ["CTRL", "CTRL", "EARLY", "AD"]
    with pytest.raises(ValueError, match="missing"):
        adnc_group(["High", np.nan])
    with pytest.raises(ValueError, match="unexpected ADNC"):
        adnc_group(["High", "Reference"])


def test_restored_fit_replays_condition_order_and_row_draws():
    labels = np.repeat([0, 1, 2], [36, 71, 53])
    values = np.random.default_rng(42).normal(size=(len(labels), 3))
    original = ConditionalPGAN(data_dim=3, n_cond=3, seed=7)
    saved = {}

    def save(step):
        if step == 5:
            saved.update(original.trainer.state_dict())

    original.fit(values, labels, steps=12, after_step=save)
    restored = ConditionalPGAN(data_dim=3, n_cond=3, seed=7)
    restored.trainer.load_state_dict(saved)
    restored.fit(values, labels, steps=7, replay_batches=restored.trainer.completed_steps)
    assert restored.trainer.completed_steps == 12
    for label in range(3):
        np.testing.assert_array_equal(restored.sample(label, 32), original.sample(label, 32))


def test_independent_rates_and_output_initialization():
    settings = TrainingSettings(d_lr_mult=0.3, prior_lr_mult=4.0, generator_output_init_gain=2)
    tuned = ConditionalPGAN(3, 2, seed=5, learning_rate=0.01, settings=settings)
    reference = ConditionalPGAN(3, 2, seed=5, learning_rate=0.01)
    assert optimizer_rates(tuned) == pytest.approx({"generator": 0.01, "critic": 0.003, "particles": 0.04})
    for (name, param), reference_param in zip(tuned.G.named_parameters(), reference.G.parameters()):
        factor = 2 if name == "net.4.weight" else 1
        np.testing.assert_array_equal(param.detach(), reference_param.detach() * factor)
    assert tuned.trainer.recipe.optimizer_family == reference.trainer.recipe.optimizer_family
    assert tuned.trainer.recipe.prior_regularizer == reference.trainer.recipe.prior_regularizer


def test_stratified_prior_uses_every_particle_during_training_and_preserves_evaluation(monkeypatch):
    import torch

    priors = pytest.importorskip("particlegan.priors")
    if not hasattr(priors, "StratifiedSamplingManipulator"):
        pytest.skip("the installed ParticleGAN release predates stratified prior sampling")

    def make(stratified):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            return ConditionalPGAN(3, 2, seed=7, recipe_name="empf",
                                   settings=TrainingSettings(stratified_prior=stratified))

    plain, stratified = make(False), make(True)
    torch.testing.assert_close(stratified.prior.z, plain.prior.z, rtol=0, atol=0)
    np.testing.assert_array_equal(stratified.sample(1, 256, seed=12), plain.sample(1, 256, seed=12))
    sampler = next(m for m in stratified.prior.manipulators if isinstance(m, priors.StratifiedSamplingManipulator))
    draw = sampler.sample_indices
    observed = []

    def record(base, batch_size, **kwargs):
        ids = draw(base, batch_size, **kwargs)
        observed.append((sampler.training, len(ids), ids.unique().numel()))
        return ids

    monkeypatch.setattr(sampler, "sample_indices", record)
    labels = np.repeat([0, 1], BATCH)
    stratified.fit(np.random.default_rng(4).normal(size=(len(labels), 3)), labels, steps=2)
    assert observed and all(row == (True, BATCH, BATCH) for row in observed)
    stratified.sample(0, 256, seed=12)
    assert observed[-1][0:2] == (False, 256)


def test_output_noise_changes_release_training_and_preserves_clean_sampling():
    import torch
    from paper_watch.alztest.neuroko_tune import receipt_settings

    records = []
    for sigma in (None, .35):
        settings = TrainingSettings(prior_sigma=.15, output_noise_std=sigma)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = ConditionalPGAN(30, 5, seed=7, recipe_name="empf", settings=settings)
        assert receipt_settings(TrainingSettings(**receipt_settings(settings))) == receipt_settings(settings)
        assert ("output_noise_std" in receipt_settings(settings)) == (sigma is not None)
        clean = model.sample(0, 1024, seed=151)
        noisy = model.trainer.sample(1024, generator=torch.Generator().manual_seed(151), output_noise=True)
        assert np.std(noisy.numpy() - clean) == pytest.approx(sigma or 0., abs=.005)
        # The benchmark always serves the release's clean output, including after fitting.
        real = np.random.default_rng(7).normal(size=(64, 30))
        model.fit(real, np.zeros(64, dtype=int), steps=1)
        assert model.trainer.output_sigma() == (sigma or 0.)
        fitted = model.sample(0, 64, seed=152)
        expected = model.trainer.sample(64, generator=torch.Generator().manual_seed(152), output_noise=False)
        np.testing.assert_array_equal(fitted, expected.numpy())
        records.append((clean, fitted, model.trainer.latent_generator.get_state()))
    np.testing.assert_array_equal(records[0][0], records[1][0])
    assert not np.array_equal(records[0][1], records[1][1])
    assert torch.equal(records[0][2], records[1][2])


@pytest.mark.parametrize("sigma", [0., .15])
def test_particle_panel_uses_the_same_rows_with_independent_native_jitter(sigma):
    import torch
    from paper_watch.alztest.neuroko_tune import particle_panel

    model = ConditionalPGAN(3, 3, seed=7, recipe_name="empf", settings=TrainingSettings(prior_sigma=sigma))
    observed = [np.arange(36).reshape(12, 3) / 11.] * 3
    original = model.sample(0, 16, seed=27)
    panel = particle_panel(model, ["ctrl", "a", "b"], observed, repeats=4, seed=73219)
    assert model.G.cond.argmax().item() == model.D.cond.argmax().item() == 0
    np.testing.assert_array_equal(model.sample(0, 16, seed=27), original)
    generator = torch.Generator().manual_seed(73220)
    model._set_cond(1)
    outputs = []
    with torch.no_grad():
        for _ in range(4):
            latent, indices = model.prior.sample(panel["particles"], fixed_first_n=True, generator=generator)
            assert torch.equal(indices, torch.arange(panel["particles"]))
            outputs.append(model.G(latent).double().numpy())
    values = np.stack(outputs)
    result = panel["targets"]["a"]
    assert result["total"] == pytest.approx(values.reshape(-1, 3).var(0).sum())
    assert result["between"] == pytest.approx(values.mean(0).var(0).sum())
    assert result["within"] == pytest.approx(values.var(0).sum(-1).mean())
    assert (result["within"] > 0) == (sigma > 0)


@pytest.mark.parametrize("field", ["lr_floor", "network_lr_floor"])
@pytest.mark.parametrize("horizon", [1200, 7000])
def test_fixed_rate_benchmark_rejects_decay_in_either_role(field, horizon):
    from paper_watch.alztest.neuroko_tune import verify_fixed_schedule

    fixed = {"lr_floor": 1., "network_lr_floor": 1., "total_steps": horizon}
    verify_fixed_schedule(get_recipe("empf", **fixed), 1200)
    with pytest.raises(ValueError, match="changes network or particle LR"):
        verify_fixed_schedule(get_recipe("empf", **(fixed | {field: .1})), 1200)


def test_fixed_rate_benchmark_rejects_delayed_staircase_decay():
    from paper_watch.alztest.neuroko_tune import verify_fixed_schedule

    recipe = get_recipe("empf", lr_schedule="exponential", lr_decay_staircase=True,
                        lr_decay_rate=0.96, lr_decay_steps=50000)
    with pytest.raises(ValueError, match="changes network or particle LR at update 50000"):
        verify_fixed_schedule(recipe, 1200)


def test_fixed_rate_audit_catches_a_temporary_change_at_optimizer_step():
    from contextlib import ExitStack
    from paper_watch.alztest.neuroko_tune import audit_optimizer_steps

    model = ConditionalPGAN(3, 2, seed=4, recipe_name="empf")
    critic = model.trainer.opt_d
    rate = critic.param_groups[0]["lr"]
    with ExitStack() as hooks:
        counts = audit_optimizer_steps(model.trainer, hooks)
        labels = np.repeat([0, 1], BATCH)
        model.fit(np.random.default_rng(9).normal(size=(len(labels), 3)), labels, steps=2)
        assert counts == {"generator_and_particles": 2, "critic": 2}
        critic.param_groups[0]["lr"] = rate / 2
        try:
            with pytest.raises(RuntimeError, match="critic LR changed at optimizer step 3"):
                critic.step()
        finally:
            critic.param_groups[0]["lr"] = rate


def test_v12_gain_diagnostic_reads_the_released_optimizer_state():
    from paper_watch.alztest.neuroko_duration import function_space_gains

    pytest.importorskip("particlegan._unified_v12")
    model = ConditionalPGAN(3, 2, seed=4, recipe_name="unified_v12")
    labels = np.repeat([0, 1], BATCH)
    model.fit(np.random.default_rng(9).normal(size=(len(labels), 3)), labels, steps=2)
    gains = function_space_gains(model.trainer)
    for role, opt in (("generator", model.trainer.opt_g), ("critic", model.trainer.opt_d)):
        expected = opt.state_dict()["unified_v12_equil"]
        assert gains[role] == {"ema_func_gain": expected["ema_func_gain"],
                               "last_step_gain": expected["last_step_gain"],
                               "probe_consumptions": opt.probe_consumptions}


def test_sampling_noise_diagnostic_restores_native_draws(monkeypatch):
    from paper_watch.alztest import neuroko_tune

    pytest.importorskip("particlegan._unified_v12")
    model = ConditionalPGAN(3, 2, seed=4, recipe_name="unified_v12", settings=TrainingSettings(prior_sigma=.025))
    observed = np.random.default_rng(22).normal(size=(2, 32, 3))
    conditions = ["control", "target"]
    original = model.sample(1, 64, seed=25)
    native = neuroko_tune.score_draw(model, 24, observed, conditions)
    alternate = neuroko_tune.score_alternate_noise(model, .025, .15, [24], observed, conditions)
    assert alternate["24"] != native
    np.testing.assert_array_equal(model.sample(1, 64, seed=25), original)

    def interrupt(*args):
        raise RuntimeError("sampling interrupted")

    monkeypatch.setattr(neuroko_tune, "score_draw", interrupt)
    with pytest.raises(RuntimeError, match="sampling interrupted"):
        neuroko_tune.score_alternate_noise(model, .025, .15, [24], observed, conditions)
    np.testing.assert_array_equal(model.sample(1, 64, seed=25), original)
