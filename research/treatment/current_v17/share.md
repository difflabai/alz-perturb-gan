# Recovering the training gap did not predict performance on new donors

**A reproducible check for groups using generated cells to prioritize drugs.** Before ranking a compound by how well it reverses a disease signature, check whether the signature carries over to samples from other people. Keep a simple baseline that uses the observed training groups directly.

![A known shift and six donor comparisons with the empirical baseline](transfer.png)

[Download the figure](transfer.png) · [All numbers and input hashes](transfer.csv) · [Replay script](transfer.py)

## What we changed

In our implementation of **ParticleGAN 0.18.0 with ALZ Unified v17**, a single generator trained on alternating batches estimated only 0.010 and 0.039 of a known distance of 2. With one model per group the estimates were 2.109 and 2.042. On a true zero, the separate estimates were 0.084 and 0.118. The empirical groups in this synthetic check shared matched noise, which made their average difference exact. [Control design](BALANCE.md) · [Measurements and the mixed-label limitation](CONTROL.md)

Both approaches used 3,000 updates in total and the same number of training examples per group. Separate models have twice the parameters and support points. We cannot attribute the change to batch order alone. The result is specific to the tested setup.

## What happened on donor data

We held out whole donors. In four internal evaluations we used cross-validation predictions. Two further evaluations reused trained folds against a separate cohort for that tissue. The evaluations overlap and are **not six independent replications**. The figure is a retrospective summary of the existing checks.

* **Group difference error** measures how far the predicted difference between two group means is from the observed difference on held data. **Energy score** also evaluates the spread of the generated samples. Each group counts equally. Within each evaluation we compare mean scores with the empirical training distribution for the same group, using the same projection and donor weighting. Lower is better. The axes differ. Small numerical differences may be noise.
* Separate fits reduced the group error in [cortical neurons](SEPARATE.md) from 1.021 with alternating batches to 0.443. The empirical reference scored 0.345. Separate fits improved energy on [held bronchial basal cells](https://github.com/difflabai/copd-perturb-gan/blob/9303df8/research/treatment/current_v17/SEPARATE.md) by 3.1% while worsening group error by 1.5%. On the external alveolar cohort the two measures moved in opposite directions again.
* **No row favored separate fits on both scores** over the empirical reference. With [osteoclasts](https://github.com/difflabai/osteoporosis-perturb-gan/blob/66acaac/research/treatment/current_v17/SEPARATE.md) the model recovered almost the entire group difference in training. It still lost to a training mean when asked to predict [bone erosion](https://github.com/difflabai/osteoporosis-perturb-gan/blob/66acaac/research/treatment/ffar4/README.md) in eight donors.

These checks assess prediction in the projects' reduced expression spaces. They cannot establish whether any intervention helps patients. We retain the assays of actual function when choosing what merits replication. An informative replication of the modeling result would use independent donors, an equally tuned empirical baseline and a treatment outcome fixed in advance.

## Reproduce the comparison

Check out the linked COPD and osteoporosis snapshots and set `LUNG` and `BONE` to those repository roots. From this folder, use the [project environment](../requirements.txt) with Matplotlib 3.10.9. The command reads four checked score files and two synthetic-control tables. No individual-level downloads or GPU are needed.

```sh
python -B transfer.py "$LUNG" "$BONE"
```

Add `--write` to rebuild the table and plot. The [training scripts](CONTROL.md) document the separate, more expensive replay.
