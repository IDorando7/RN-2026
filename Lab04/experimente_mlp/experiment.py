"""Experimente locale pentru MLP 784-100-10. Păstrați codul privat.

Rulați separat fiecare configurație: timpii rulărilor concurente nu sunt
benchmark-uri Kaggle. sklearn este folosit numai pentru split; modelul,
regularizările și optimizatorii sunt implementați cu NumPy.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
threadpool_limits(1, user_api='blas')
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1])
p.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'results')
p.add_argument('--epochs', type=int, default=200)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--split', type=int, default=1)
p.add_argument('--noise', type=float, default=0.25)
p.add_argument('--dropout', type=float, default=0)
p.add_argument('--mixup', type=float, default=0)
p.add_argument('--l2', type=float, default=0.0001)
p.add_argument('--lr', type=float, default=0.05)
p.add_argument('--power', type=float, default=0.5)
p.add_argument('--adam', action='store_true')
p.add_argument('--ema', type=float, default=0)
p.add_argument('--same-class', action='store_true')
p.add_argument('--noise-mode', choices=('additive', 'multiplicative'), default='additive')
args = p.parse_args()
if args.epochs < 1 or not 0 <= args.dropout < 1 or not 0 <= args.ema < 1:
    p.error('epochs >= 1; dropout și ema în intervalul [0, 1).')
if args.lr <= 0 or args.noise < 0 or args.mixup < 0 or args.l2 < 0 or args.power <= 0:
    p.error('lr și power pozitive; noise, mixup și l2 nenegative.')
t0 = time.perf_counter()
rng = np.random.default_rng(args.seed)
with np.load(args.data_dir / 'train.npz') as d:
    raw, y = (d['data'], d['labels'])
ti, vi = train_test_split(np.arange(len(y)), test_size=0.2, random_state=args.split, stratify=y)
# Transformare separată pe fiecare exemplu; media se învață numai pe train.
x = (raw.astype('float32') / 255) ** args.power
x *= 10 / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-08)
mean = x[ti].mean(0)
x -= mean
xt, xv, yt, yv = (x[ti], x[vi], y[ti], y[vi])
params = [(rng.standard_normal((784, 100)) * np.sqrt(2 / 784)).astype('float32'), np.zeros(100, 'float32'), (rng.standard_normal((100, 10)) * np.sqrt(2 / 110)).astype('float32'), np.zeros(10, 'float32')]
v = [np.zeros_like(w) for w in params]
vv = [w.copy() for w in v]
ema = [w.copy() for w in params]

def forward(x, ps):
    h = np.maximum(x @ ps[0] + ps[1], 0)
    z = h @ ps[2] + ps[3]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(1, keepdims=True)
    return (h, z, pr)

def evaluate(x, y, ps):
    loss = 0.0
    preds = []
    for s in range(0, len(y), 1024):
        _, z, pr = forward(x[s:s + 1024], ps)
        yy = y[s:s + 1024]
        loss += float((np.log(np.exp(z).sum(1)) - z[np.arange(len(yy)), yy]).sum())
        preds.append(pr.argmax(1))
    pred = np.concatenate(preds)
    return (float(np.mean(pred == y)), loss / len(y), pred)
best = (-1, -float('inf'))
bestps = None
history = []
step = 0
for ep in range(1, args.epochs + 1):
    rate = args.lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * (ep - 1) / args.epochs)))
    order = rng.permutation(len(yt))
    for s in range(0, len(yt), 128):
        b = order[s:s + 128]
        xb = xt[b].copy()
        yb = yt[b]
        n = len(b)
        targets = np.zeros((n, 10), 'float32')
        targets[np.arange(n), yb] = 1
        if args.mixup:
            perm = rng.permutation(n)
            if args.same_class:
                for label in range(10):
                    ix = np.flatnonzero(yb == label)
                    perm[ix] = rng.permutation(ix)
            lam = rng.beta(args.mixup, args.mixup, size=(n, 1)).astype('float32')
            xb = lam * xb + (1 - lam) * xb[perm]
            targets = lam * targets + (1 - lam) * targets[perm]
        if args.noise:
            noise = rng.standard_normal(xb.shape, dtype=np.float32) * args.noise
            xb += noise if args.noise_mode == 'additive' else noise * (xb + mean)
        h = np.maximum(xb @ params[0] + params[1], 0)
        if args.dropout:
            mask = (rng.random(h.shape, dtype=np.float32) >= args.dropout).astype(np.float32) / (1 - args.dropout)
            hd = h * mask
        else:
            hd = h
        z = hd @ params[2] + params[3]
        z -= z.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
        # Cross-entropy cu etichete one-hot sau soft (mixup).
        dz = (pr - targets) / n
        gw2 = hd.T @ dz + args.l2 * params[2]
        gb2 = dz.sum(0)
        dh = dz @ params[2].T
        if args.dropout:
            dh *= mask
        dh *= h > 0
        grads = [xb.T @ dh + args.l2 * params[0], dh.sum(0), gw2, gb2]
        step += 1
        for w, g, m, sq in zip(params, grads, v, vv):
            if args.adam:
                m *= 0.9
                m += 0.1 * g
                sq *= 0.999
                sq += 0.001 * g * g
                w -= rate * (m / (1 - 0.9 ** step)) / (np.sqrt(sq / (1 - 0.999 ** step)) + 1e-08)
            else:
                m *= 0.9
                m += g
                w -= rate * m
        if args.ema:
            for a, w in zip(ema, params):
                a *= args.ema
                a += (1 - args.ema) * w
    if ep == 1 or ep % 5 == 0 or ep == args.epochs:
        acc, loss, pred = evaluate(xv, yv, params)
        source = 'raw'
        ps = params
        if args.ema:
            ea, el, ee = evaluate(xv, yv, ema)
            if (ea, -el) > (acc, -loss):
                acc, loss, pred = (ea, el, ee)
                source = 'ema'
                ps = ema
        if (acc, -loss) > best:
            best = (acc, -loss)
            bestps = [w.copy() for w in ps]
            bestep = ep
            bestpred = pred.copy()
            bestsource = source
        history.append(dict(epoch=ep, acc=acc, loss=loss, source=source, seconds=time.perf_counter() - t0))
        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            print(args.name, ep, round(acc * 100, 4), round(loss, 5), source, 'best', round(best[0] * 100, 4), bestep, 'sec', round(time.perf_counter() - t0, 1), flush=True)
train_acc, train_loss, _ = evaluate(xt, yt, bestps)
result = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, best_acc=best[0], best_loss=-best[1], best_epoch=bestep, best_source=bestsource, train_acc=train_acc, train_loss=train_loss, seconds=time.perf_counter() - t0, history=history)
args.output_dir.mkdir(parents=True, exist_ok=True)
base = args.output_dir / args.name
base.with_suffix('.json').write_text(json.dumps(result, indent=2))
np.savez(base.with_suffix('.npz'), **dict(zip(('W1', 'b1', 'W2', 'b2'), bestps)), pixel_mean=mean, val_indices=vi, val_predictions=bestpred)
print('RESULT', json.dumps({k: v for k, v in result.items() if k != 'history'}), flush=True)
