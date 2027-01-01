"""Exploratory sample size and association test controls in SENSITIVITY.md."""
import numpy as np
import paired455 as A
import follow455 as B
import bridge455 as C


def methods(x, y, p, q):
    x, p = C.transform(x, p)
    y, q = C.transform(y, q)
    train = np.column_stack((C.scale(x) * x, C.scale(y) * y))
    axes = np.linalg.svd(train, full_matrices=False)[2][:128]
    test = np.column_stack((C.scale(x) * p, C.scale(y) * q))
    mixed = test @ axes.T
    return {'C': [p], 'AE': [q], 'softC': [p @ B.whitening(x)],
            'mixed': [mixed], 'equalPC': [B.norm(mixed)],
            'max128': np.hsplit(mixed @ axes, 2), 'max256': [p, q]}


def scores(blocks, noise, targets):
    null, alt = (np.stack(v, axis=-1)
                 for v in zip(*(B.score(x, noise, targets, False) for x in blocks)))
    mu, sd = null[:A.CAL].mean(0), null[:A.CAL].std(0)
    return ((null - mu) / sd).max(-1), ((alt - mu) / sd).max(-1)


def run(bank, n, seed, rows, checks):
    with np.load(B.U / ('U_pack1.npz' if bank == 'U' else 'U2_pack1_plain.npz')) as d:
        names = d['names'].tolist()
        a, b = (B.norm(d[k][:n].astype(float)) for k in ('own', 'z'))
        roots = np.abs(a-b).max(0) < 1e-5
        assert np.array(names)[roots].tolist() == ['brain', 'lr']
        targets = np.column_stack((a, b))
    noise = np.random.default_rng(seed).standard_normal((B.BLOCK + A.ALT, n))
    noise -= noise.mean(1, keepdims=True)
    for pair in '67':
        (x, p), (y, q) = (B.load_codes(k+pair, bank) for k in ('C', 'AE'))
        sets = [methods(x[i], y[i], p[i, :n], q[i, :n]) for i in range(2)]
        for name in sets[0]:
            label = dict(bank=bank, n=n, pair=pair, method=name)
            codes = [v[name] for v in sets]
            null, alt = (np.stack(v, -1) for v in
                         zip(*(scores(z, noise, targets) for z in codes)))
            mu, sd = null[:A.CAL].mean(0), null[:A.CAL].std(0)
            cuts = A.hits(null[:A.CAL], mu, sd)
            fp = A.hits(null[A.CAL:], mu, sd, cuts).mean(0)
            assert fp.max() <= .065 and fp[[0, 1, 3, 4]].min() >= .035
            checks.append(dict(**label, **dict(zip(A.TESTS, fp))))
            hits = A.hits(alt, mu, sd, cuts)
            if name == 'mixed':
                _, ref = B.score_one([z[0] for z in codes], noise, targets, False)
                np.testing.assert_array_equal(hits, ref)
            for i, test in enumerate(A.TESTS):
                for j, kind in enumerate(('own', 'full')):
                    rates = hits[:, 8*j:8*(j+1), i].mean(0)
                    rows.append(dict(**label, test=test, target=kind, avg=rates.mean(),
                                     six=rates[~roots].mean(), lowest=rates.min(),
                                     **dict(zip(names, rates))))
    print('checked', bank, n, flush=True)


if __name__ == '__main__':
    rows, checks = [], []
    for i, bank in enumerate(('U', 'U2')):
        for j, n in enumerate((1000, 272)):
            run(bank, n, 4552906 + 2*i + j, rows, checks)
    A.write('sensitivity.csv', rows)
    A.write('sensitivity_null.csv', checks)
