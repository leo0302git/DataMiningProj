"""Small paired screen of three pure-rule Abalone changes.

Run from Proj/: .venv/bin/python experiments/abalone_three_paths.py
Four processes evaluate a fixed reference and three independent changes on the
same three folds. Each completed fold is saved, so rerunning resumes it.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models/rrl'))

from analysis.eda import load_abalone
from models.rrl.abalone import (cut_points, initialize_paired, prepare,
                                project_fanin, rule_diagnostics)
from models.rrl.abalone_refine import predict_refit, refit
from rrl.models import RRL

OUTPUT = ROOT / 'results/abalone/three_paths'
METHODS = ('reference', 'ordinal', 'replace_rules', 'learn_cuts')
SEED = 314
FOLDS = 3
EPOCHS = 200
CUTS = 50
WIDTH = 128
CAP = 4


def split_indices(n):
    return list(KFold(FOLDS, shuffle=True, random_state=11).split(np.arange(n)))


def score(y, pred):
    error = np.asarray(pred) - np.asarray(y)
    tail = np.asarray(y) >= 20
    return dict(rmse=float(np.sqrt(np.mean(error**2))),
                mae=float(np.mean(np.abs(error))),
                r2=float(1 - np.sum(error**2)/np.sum((y-np.mean(y))**2)),
                tail_n=int(tail.sum()),
                tail_mae=float(np.mean(np.abs(error[tail]))) if tail.any() else None)


def ordinal_cutoffs(y):
    """Initial cumulative-logit thresholds from training labels only."""
    levels = np.arange(int(y.min()), int(y.max()))
    p = np.clip((y[:, None] > levels).mean(0), .01, .99)
    return levels, torch.nn.Parameter(torch.tensor(-np.log(p/(1-p)), dtype=torch.float32))


def ordinal_output(model, cutoffs, X, minimum):
    score_value = model.net(X).flatten()
    logits = score_value[:, None] - torch.sort(cutoffs).values[None, :]
    return logits, minimum + torch.sigmoid(logits).sum(1)


def replace_weak_rules(model, X, target, optimizer, maximum=12):
    """Replace constant/duplicate or low-weight nodes with training-residual pairs."""
    with torch.no_grad():
        inputs = torch.from_numpy(X)
        literals = model.net.layer_list[0].binarized_forward(inputs).numpy().astype(bool)
        rules = model.net.layer_list[1].binarized_forward(torch.from_numpy(literals.astype('float32'))).numpy().astype(bool)
        residual = target - model.net(inputs).flatten().numpy()
        residual -= residual.mean()
        centered = literals.astype(float) - literals.mean(0)
        strength = np.abs(centered.T @ residual) / np.maximum(np.linalg.norm(centered, axis=0), 1e-8)
        pool = np.argsort(-strength, kind='stable')[:24]
        layer = model.net.layer_list[1]
        head = model.net.layer_list[-1].fc1.weight
        replaced = 0
        for kind, part, offset in [('and', layer.con_layer, 0),
                                   ('or', layer.dis_layer, layer.con_layer.n)]:
            candidates = []
            for a_index, a in enumerate(pool):
                for b in pool[a_index+1:]:
                    active = literals[:, a] & literals[:, b] if kind == 'and' else literals[:, a] | literals[:, b]
                    prevalence = active.mean()
                    if not .03 <= prevalence <= .97:
                        continue
                    centered_rule = active.astype(float) - prevalence
                    gain = abs(centered_rule @ residual) / max(np.linalg.norm(centered_rule), 1e-8)
                    candidates.append((gain, int(a), int(b), centered_rule @ residual,
                                       centered_rule @ centered_rule))
            candidates.sort(reverse=True)
            if not candidates:
                continue
            old = rules[:, offset:offset+part.n]
            seen = set()
            weak = []
            for node in range(part.n):
                signature = old[:, node].tobytes()
                if old[:, node].all() or not old[:, node].any() or signature in seen:
                    weak.append(node)
                seen.add(signature)
            weak += [int(j) for j in np.argsort(np.abs(head[0, offset:offset+part.n].numpy()))
                     if j not in weak]
            for node, (_, a, b, covariance, variance) in zip(weak[:maximum], candidates):
                part.W[:, node].fill_(.1)
                part.W[[a, b], node] = .9
                head[0, offset+node] = float(np.clip(covariance/variance, -1., 1.))
                for parameter, index in [(part.W, (slice(None), node)),
                                         (head, (0, offset+node))]:
                    state = optimizer.state.get(parameter, {})
                    for name in ('exp_avg', 'exp_avg_sq'):
                        if name in state:
                            state[name][index] = 0
                replaced += 1
        project_fanin(model, CAP)
        return replaced


def fit_one(train, test, method, epochs=EPOCHS):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    X, state = prepare(train, transform='log')
    Xt, _ = prepare(test, state)
    y = train.Rings.to_numpy(float)
    y_mean, y_std = float(y.mean()), float(y.std())
    target = ((y-y_mean)/y_std).astype('float32')
    state.update(y_mean=y_mean, y_std=y_std)
    dims = [(len(state['categories'])-1, X.shape[1]-len(state['categories'])+1), CUTS, WIDTH, 1]
    model = RRL(dim_list=dims, device_id='cpu', distributed=False, use_nlaf=True,
                alpha=.999, beta=8, gamma=3, temperature=1.,
                cut_points=cut_points(X[:, dims[0][0]:], y, CUTS, 'quantile'))
    initialize_paired(model, state, SEED, max_fanin=CAP)
    model.net.t.requires_grad_(False)

    levels, cutoffs = ordinal_cutoffs(y) if method == 'ordinal' else (None, None)
    parameters = [p for p in model.net.parameters() if p.requires_grad]
    if method == 'learn_cuts':
        binary = model.net.layer_list[0]
        initial = binary.cl.detach().clone()
        del binary._buffers['cl']
        binary.register_parameter('cl', torch.nn.Parameter(initial.clone()))
        parameters = [p for p in model.net.parameters() if p.requires_grad and p is not binary.cl]
        optimizer = torch.optim.Adam([{'params': parameters, 'lr': .002},
                                      {'params': [binary.cl], 'lr': .0002}])
        low = torch.tensor(np.quantile(X[:, dims[0][0]:], .01, axis=0), dtype=torch.float32)
        high = torch.tensor(np.quantile(X[:, dims[0][0]:], .99, axis=0), dtype=torch.float32)
    else:
        if cutoffs is not None:
            parameters.append(cutoffs)
        optimizer = torch.optim.Adam(parameters, lr=.002)

    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(target),
                                      torch.from_numpy(y.astype('float32'))),
                        batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    replaced = 0
    cut_grad_max = 0.
    cut_shift_before_clamp = 0.
    for epoch in range(epochs):
        lr = .002 * .75**(epoch//100)
        optimizer.param_groups[0]['lr'] = lr
        for xb, yb, raw_y in loader:
            optimizer.zero_grad()
            if cutoffs is not None:
                logits, _ = ordinal_output(model, cutoffs, xb, levels[0])
                loss = F.binary_cross_entropy_with_logits(logits, (raw_y[:, None] > torch.from_numpy(levels)).float())
            else:
                loss = F.huber_loss(model.net(xb).flatten(), yb, delta=1.)
            loss.backward()
            if method == 'learn_cuts' and binary.cl.grad is not None:
                cut_grad_max = max(cut_grad_max, float(binary.cl.grad.abs().max()))
            optimizer.step()
            if method == 'learn_cuts':
                cut_shift_before_clamp = max(cut_shift_before_clamp,
                                             float((binary.cl.detach()-initial).abs().max()))
            model.clip()
            project_fanin(model, CAP)
            if method == 'learn_cuts':
                with torch.no_grad():
                    binary.cl.clamp_(min=low[None, :], max=high[None, :])
        if method == 'replace_rules' and epoch+1 == epochs//2:
            replaced = replace_weak_rules(model, X, target, optimizer)

    head = refit(model, state, train, 'rules', .1)
    assert not head['linear_weights'] and head['hinge_knots'] is None
    pred = predict_refit(model, state, test, head)
    result = dict(method=method, epochs=epochs, replaced_nodes=replaced,
                  **score(test.Rings.to_numpy(float), pred),
                  **rule_diagnostics(model, X))
    if method == 'ordinal':
        with torch.no_grad():
            _, ordinal_pred = ordinal_output(model, cutoffs, torch.from_numpy(Xt), levels[0])
        result['ordinal_direct'] = score(test.Rings.to_numpy(float), ordinal_pred.numpy())
        result['ordinal_values'] = ordinal_pred.numpy()
    if method == 'learn_cuts':
        result['mean_cut_shift'] = float((binary.cl.detach()-initial).abs().mean())
        result['cut_grad_max'] = cut_grad_max
        result['cut_shift_before_clamp'] = cut_shift_before_clamp
    return result, pred


def run_method(method, output, epochs):
    frame = load_abalone()
    rows = []
    for fold, (tr, te) in enumerate(split_indices(len(frame))):
        folder = output / method
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'fold_{fold}.json'
        if path.exists():
            row = json.loads(path.read_text())
        else:
            start = time.monotonic()
            row, pred = fit_one(frame.iloc[tr], frame.iloc[te], method, epochs)
            direct = row.pop('ordinal_values', None)
            row.update(fold=fold, seed=SEED, seconds=time.monotonic()-start,
                       train_indices=tr.tolist(), test_indices=te.tolist())
            predictions = dict(index=te, Rings=frame.iloc[te].Rings.to_numpy(), prediction=pred)
            if direct is not None:
                predictions['ordinal_direct'] = direct
            pd.DataFrame(predictions).to_csv(folder / f'fold_{fold}_predictions.csv', index=False)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(row, indent=2) + '\n')
            os.replace(temporary, path)
        rows.append(row)
        print(method, fold, 'RMSE', round(row['rmse'], 4), 'MAE', round(row['mae'], 4), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        frame = load_abalone().iloc[:256]
        for method in METHODS:
            result, prediction = fit_one(frame.iloc[:192], frame.iloc[192:], method, 2)
            assert np.isfinite(prediction).all() and np.isfinite(result['rmse'])
            print(method, result['rmse'])
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    design = dict(methods=list(METHODS), seed=SEED, folds=FOLDS, epochs=args.epochs,
                  cuts=CUTS, width=WIDTH, cap=CAP, split_seed=11,
                  data=str(ROOT / 'data/raw/abalone/abalone.data'))
    design_path = output / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError('Saved design differs; use a new output directory')
    design_path.write_text(json.dumps(design, indent=2) + '\n')
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(run_method, method, output, args.epochs): method for method in METHODS}
        results = {futures[future]: future.result() for future in as_completed(futures)}
    rows = []
    for method in METHODS:
        for row in results[method]:
            rows.append({key: row[key] for key in ('method', 'fold', 'rmse', 'mae', 'r2', 'tail_n',
                                                   'tail_mae', 'hard_edges', 'nonconstant_rules',
                                                   'distinct_nonconstant_rules', 'seconds')})
            if method == 'ordinal':
                rows.append(dict(rows[-1], method='ordinal_direct',
                                 **row['ordinal_direct']))
    pd.DataFrame(rows).to_csv(output / 'summary.csv', index=False)
    print(pd.DataFrame(rows).groupby('method')[['rmse', 'mae', 'r2', 'tail_mae', 'hard_edges']].mean())


if __name__ == '__main__':
    main()
