"""Bound the count alive without prior nursing-home admission from two published margins."""

from calibrate import read, write


def main():
    by_arm = {}
    rows = []
    for r in read("status_margins.csv"):
        n, h, a = (int(r[k]) for k in ("randomized", "never_admitted", "alive"))
        if not (0 <= h <= n and 0 <= a <= n):
            raise ValueError("Marginal count exceeds the site-arm population")
        values = (n, max(0, h + a - n), min(h, a))
        by_arm[r["setting"], r["arm"]] = values
    for arm in ("active", "control"):
        groups = [v for (site, a), v in by_arm.items() if a == arm]
        by_arm["Three-country", arm] = tuple(
            sum(col) for col in zip(*groups, strict=True)
        )
    for site in dict.fromkeys(k[0] for k in by_arm):
        n, lo, hi = by_arm[site, "active"]
        m, cl, ch = by_arm[site, "control"]
        rows.append(
            dict(
                setting=site,
                active_n=n,
                active_min=lo,
                active_max=hi,
                control_n=m,
                control_min=cl,
                control_max=ch,
                difference_min=lo / n - ch / m,
                difference_max=hi / n - cl / m,
            )
        )
    write("clinical_bounds.csv", rows)


if __name__ == "__main__":
    main()
