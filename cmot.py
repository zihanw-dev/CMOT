"""Continuous masked optimal transport for frozen gaze features."""

import itertools
import math

import torch
from torch.nn import functional as F


def directions(angles):
    """Convert yaw and pitch in radians to unit vectors."""
    yaw, pitch = angles.unbind(-1)
    return F.normalize(
        torch.stack((-pitch.cos() * yaw.sin(), -pitch.sin(), -pitch.cos() * yaw.cos()), dim=-1),
        dim=-1,
    )


def angular_error(prediction, labels):
    """Return one angular error in degrees per example."""
    u, v = directions(prediction.double()), directions(labels.double())
    sine = torch.cross(u, v.expand_as(u), dim=-1).norm(dim=-1)
    return torch.atan2(sine, (u * v).sum(-1)).rad2deg()


def transform(x, power):
    return F.normalize(x.clamp_min(0).pow(power), dim=1, eps=1e-8)


def solve(gram, rhs):
    return torch.linalg.solve(gram.double(), rhs.double()).float()


def ridge(x, y, weights, strength):
    """Weighted ridge regression with an unpenalized intercept."""
    weights = weights / weights.sum()
    mean_x, mean_y = weights @ x, weights @ y
    centered = x - mean_x
    left = centered.T * weights[None]
    gram = left @ centered
    gram.diagonal().add_(strength * gram.diagonal().mean().clamp_min(1e-12))
    w = solve(gram, left @ (y - mean_y))
    return w, mean_y - mean_x @ w


def teacher_grid(backbone):
    """Return the feature/regularization grid and the source weighting grid."""
    presets = [
        (1.0, 0.1),
        (1.0, 1.0),
        (1.25, 1.0),
        (1.0, 10.0),
        (0.5, 75.0),
        (1.0, 50.0),
        (1.0, 75.0),
        (0.5, 50.0),
    ]
    weights = [
        (0.0, None, 0.0),
        (1.0, 0.25, 0.0),
        (2.0, 0.1, 2.0),
        (2.0, 0.15, 2.0),
        (2.0, 0.15, 3.0),
    ]
    if backbone == "res50":
        for p, reg in itertools.product(
            (0.5, 1.0, 1.25), (0.025, 0.25, 1.0, 4.0, 16.0, 32.0, 64.0, 128.0)
        ):
            if (p, 4 * reg) not in presets:
                presets.append((p, 4 * reg))
        weights[2:2] = [(1.0, 0.25, 2.0), (1.5, 0.15, 2.0)]
        weights.extend([(2.5, 0.15, 2.0), (3.0, 0.15, 2.0)])
    return presets, weights


def fit_teacher(x, y, target, val, labels, backbone):
    """Select the feature transformation and source weights on validation data."""
    presets, weights = teacher_grid(backbone)
    best_score = math.inf
    history = []
    for power, reg in presets:
        a, b, v = [transform(z, power) for z in (x, target, val)]
        base = ridge(a, y, a.new_ones(len(a)), reg)
        center = (b @ base[0] + base[1]).mean(0)
        similarity = F.normalize(a, dim=1) @ F.normalize(b, dim=1).mean(0)
        similarity = (similarity - similarity.mean()) / similarity.std().clamp_min(1e-8)
        for gain, width, tilt in weights:
            if width is None:
                w, bias = base
            else:
                distance = ((y - gain * center) / width).square().sum(1)
                weight = (-0.5 * distance + tilt * similarity).clamp(-10, 5).exp()
                w, bias = ridge(a, y, weight, reg)
            score = float(angular_error(v @ w + bias, labels).mean())
            history.append(
                dict(power=power, ridge=reg, gain=gain, width=width, tilt=tilt, val=score)
            )
            if score < best_score:
                best_score = score
                choice = (power, w, bias, len(history) - 1)
    if not math.isfinite(best_score):
        raise ValueError("No finite teacher score")
    return choice, history


def calibrate(w, bias, target, val, labels):
    """Fit scale and offset on both axes, then refine one axis at a time."""
    grid = val.new_tensor(
        list(itertools.product((0.75, 1.0, 1.25, 1.5, 1.75, 2.0), (0.0, 0.5, 1.0, 1.5, 2.0)))
    )
    center = (target @ w + bias).mean(0)
    pred = grid[:, 0, None, None] * (val @ w + bias - center) + grid[:, 1, None, None] * center

    def best(candidates):
        return int(angular_error(candidates, labels).mean(1).argmin())

    choice = [best(pred)] * 2
    for axis in range(2):
        candidates = pred.clone()
        candidates[:, :, 1 - axis] = pred[choice[1 - axis], :, 1 - axis]
        choice[axis] = best(candidates)
    gain, offset = grid[choice].T
    return (
        gain * w,
        gain * bias + (offset - gain) * center,
        dict(gain=gain.tolist(), offset=offset.tolist()),
    )


def density_ratio(y, pseudo):
    """Estimate the target-to-source label ratio using chordal Gaussian kernels."""
    anchors = directions(y)

    def density(labels):
        distance = (1 - anchors @ directions(labels).T).clamp_min(0)
        return (-distance / 0.12**2).exp().mean(1)

    return ((density(pseudo) + 1e-5) / (density(y) + 1e-5)).clamp(0.05, 20.0)


def membership(y, k, tau, hard=False):
    """Evaluate normalized powers of overlapping geodesic bumps on a K by K grid."""
    axis = torch.linspace(-0.6, 0.6, k)
    centers = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    centers = directions(centers).to(y.device)
    radius = 1.4 * math.sqrt(2) * 0.6 / (k - 1)
    cosine = directions(y.clamp(-0.6, 0.6)) @ centers.T
    bump = (1 - cosine.clamp(-1 + 1e-7, 1 - 1e-7).acos() / radius).clamp_min(0.0)
    if hard:
        return F.one_hot(bump.argmax(1), k * k).float()
    # Divide by the maximum before exponentiation to avoid vanishing row sums.
    weights = (bump / bump.amax(1, keepdim=True).clamp_min(1e-20)).pow(tau)
    return weights / weights.sum(1, keepdim=True).clamp_min(1e-20)


def marginals(y, pseudo, ratio, k, tau, hard=False):
    source = membership(y, k, tau, hard) * ratio[:, None]
    target = membership(pseudo, k, tau, hard)
    prior = target.mean(0)
    keep = (source.sum(0) > 1e-7) & (target.sum(0) > 1e-7)
    if not keep.any():
        raise ValueError("No label channels have support in both domains")
    a, b = [x[:, keep] / x[:, keep].sum(0) for x in (source, target)]
    return a, b, prior[keep] / prior[keep].sum(), float(prior[~keep].sum())


def sinkhorn(cost, a, b, prior, epsilon, collapsed=False, steps=100):
    """Scale the shared Gibbs kernel and aggregate channel plans."""
    kernel = (-cost / epsilon).exp()
    if collapsed:
        kernel = kernel * ((a * prior) @ b.T)
        a, b = (a @ prior)[:, None], (b @ prior)[:, None]
        prior = prior.new_ones(1)
    v = torch.ones_like(b)
    for _ in range(steps):
        u = a / (kernel @ v).clamp_min(1e-35)
        v = b / (kernel.T @ u).clamp_min(1e-35)
    plan = kernel * ((u * prior) @ v.T)
    residual = ((plan.sum(1) - a @ prior).abs().sum() + (plan.sum(0) - b @ prior).abs().sum()) / 2
    return plan, float(residual)


def residual_head(z, pred, plan, y):
    """Regress transported source labels minus teacher predictions in the dual."""
    mass = plan.sum(0)
    delta = plan.T @ y / mass.clamp_min(1e-20)[:, None] - pred
    prob = mass / mass.sum()
    mean_z, mean_delta = prob @ z, prob @ delta
    scale = prob.sqrt()[:, None]
    centered = (z - mean_z) * scale
    gram = centered @ centered.T
    gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-10))
    w = centered.T @ solve(gram, (delta - mean_delta) * scale)
    return w, mean_delta - mean_z @ w


def fit_transport(source, y, target, w, bias, val, labels, method, tau):
    """Return the validation-selected residual head and the complete search trace."""
    pseudo = target @ w + bias
    prediction = val @ w + bias
    ratio = density_ratio(y, pseudo)
    cost = (1 - source @ target.T).clamp_min(0)
    mixes = (0.1, 0.25, 0.5, 1.0, 1.5)
    best = math.inf
    history = []
    for k in (2, 3, 4, 5, 6, 8):
        a, b, r, lost = marginals(y, pseudo, ratio, k, tau, method == "hard")
        for eps in (0.04, 0.08, 0.16):
            plan, res = sinkhorn(cost, a, b, r, eps, method == "collapsed")
            dw, db = residual_head(target, pseudo, plan, y)
            pred = prediction + val.new_tensor(mixes)[:, None, None] * (val @ dw + db)
            scores = angular_error(pred, labels).mean(1).tolist()
            for mix, score in zip(mixes, scores):
                history.append(
                    dict(k=k, epsilon=eps, alpha=mix, val=score, excluded_mass=lost, residual=res)
                )
                if score < best:
                    best = score
                    selected = (w + mix * dw, bias + mix * db, len(history) - 1)
    if not math.isfinite(best):
        raise ValueError("No finite transport score")
    return selected, history
