"""Strong checks for numerical and data alignment, separate from patient results."""

import itertools
import unittest

import numpy as np
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import precision_batch as bat
    import precision_eval as e
    import precision_infer as z
require_local(bat, z, e)


class Precision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = e.evaluate(True)

    def test_host_embedding(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            base = torch.nn.Embedding(11, 4, dtype=torch.bfloat16)
            v = torch.tensor([[1, 5, 9, 2], [2, 5, 5, 9]])
            a = base(v).detach()
            wrapped = z.Table(base)
            self.assertTrue(torch.equal(wrapped(v), a))
            self.assertTrue(torch.equal(wrapped.float()(v), a.float()))

    def test_tv(self):
        v = np.eye(3)
        np.testing.assert_array_equal(bat.tv(v, v), np.zeros(3))
        self.assertEqual(bat.tv(v[0], v[1]), 1.0)
        self.assertAlmostEqual(bat.tv(v[0], np.full(3, 1 / 3)), 2 / 3)

    def test_vectors(self):
        stats = z.read(z.LOG)
        ctrl = z.read(bat.LOG)
        self.assertTrue(ctrl.replayed.all() and stats.repeated.all())
        self.assertEqual(len(stats), len(z.TYPES) * z.N)
        self.assertTrue(ctrl.key.equals(stats.key))
        self.assertTrue(stats.prompt_hash.is_unique)
        self.assertEqual(ctrl.key.eq("blank").sum(), len(z.TYPES))
        self.assertTrue(ctrl.tokens.equals(stats.tokens))

    def test_same_and_different(self):
        d = self.tables["distances"]
        self.assertTrue(((d.left_drug == d.right_drug) == (d.kind == "same")).all())
        self.assertTrue(d.distance.between(0, 1.000001).all())
        self.assertFalse((d.left == d.right).any())
        self.assertTrue(d.gap.eq((d.left_tokens - d.right_tokens).abs()).all())
        for (mode, tissue), sub in d.groupby(["mode", "tissue"]):
            n = 117 if e.BRAIN else 45
            self.assertEqual((sub.kind == "same").sum(), n)
            with np.load(
                z.P / ((tissue if mode == "fp32" else "batch_" + tissue) + ".npz"),
                allow_pickle=False,
            ) as data:
                v = data["positive"].astype(float)
            if mode == "original":
                continue
            a = self.tables["scores"].query("mode==@mode")
            ix = a.set_index("key").pindex
            x = sub.iloc[:11]
            check = 1 - np.minimum(v[ix.loc[x.left]], v[ix.loc[x.right]]).sum(axis=1)
            np.testing.assert_allclose(check, x.distance, atol=1e-6)

    def test_signal(self):
        t = self.tables["summary"]
        t = t[(t.length == "all") & (t.form == "main") & (t.source != "fixed")]
        w = t.pivot(index="tissue", columns="mode", values="within")
        self.assertTrue((w.fp32 > w.single / 2).all())
        controls = self.tables["controls"]
        for v in controls.itertuples():
            self.assertLess(v.median, w.at[v.tissue, "fp32"] / 10)

    def test_switches(self):
        s = self.tables["scores"]
        c = self.tables["choices"].query("field=='score'")
        self.assertEqual(len(c), 9)
        for k in c.itertuples():
            a = s[s["mode"] == k.mode]
            if e.BRAIN:
                u, v = (
                    set(a.loc[a["style"] == h].nlargest(4, "score").molecule)
                    for h in (k.left, k.right)
                )
                self.assertEqual(len(u - v), k.switched)
                self.assertEqual(k.switched, 2 if k.left == "A" else 3)
                continue
            h = a[
                a.form.eq("main")
                & a.mcg.isin([100, 320, k.fp_mcg] if k.fp_mcg else [0])
            ]
            rows = {(r.molecule, r.version, r.style): r.score for r in h.itertuples()}
            self.assertEqual(len(rows), 6 * (7 if k.fp_mcg else 1))

            def count_switch(keys, rows=rows):
                def best(code):
                    f = min if e.BONE else max
                    return f(e.IDS, key=lambda m: rows[m, keys[m], code])

                return best("decimal") != best("scientific")

            idx = range(7 if k.fp_mcg else 1)
            emp = sum(
                count_switch(dict(zip(e.IDS, parts, strict=True)))
                for parts in itertools.product(idx, repeat=3)
            )
            self.assertEqual(emp, k.switched)
            if not k.fp_mcg:
                self.assertEqual(emp, 1)


if __name__ == "__main__":
    unittest.main()
