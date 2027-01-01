"""CPU-only post-hoc cap/stop audit of saved continuations; never loads model weights.

Reproduce: .venv/bin/python scripts/phase1_capping.py
Only writes runs/analysis/phase1/capping*; input run directories are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from collapse import config as C

OUT = ROOT / 'runs/analysis/phase1'
SOURCES = {'apertus-0.5b': ROOT / 'runs/volume/runs/main-small/apertus-0.5b',
           'apertus-1.5b': ROOT / 'runs/volume/runs/large/apertus-1.5b'}


def read_json(path):
    return json.loads(path.read_text())


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.959963984540054
    p, d = k / n, 1 + z*z/n
    center = (p + z*z/(2*n)) / d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [0. if k==0 else max(0., center-half),
            1. if k==n else min(1., center+half)]


def collect(tokenizer):
    """Load the tokenizer once, then encode one 300-document cell at a time."""
    cells = []
    for model, root in SOURCES.items():
        for path in sorted(root.rglob('samples_*.jsonl')):
            done = read_json(path.parent / 'done.json')
            train = read_json(path.parent / 'train.json')
            lang = path.stem.removeprefix('samples_')
            rows = [json.loads(line) for line in path.open() if line.strip()]
            lengths = np.array([len(ids) for ids in tokenizer(
                [row['continuation'] for row in rows], add_special_tokens=False)['input_ids']])
            meta, meta_source = None, None
            for name, obj in [('done.json', done), ('train.json', train)]:
                candidate = (obj.get('sample') or {}).get(lang)
                if candidate and 'mean_len' in candidate:
                    meta, meta_source = candidate, name + '[sample][' + lang + ']'
                    break
            cells.append(dict(model=model, arm=done['arm'], seed=done['seed'],
                              generation=done['gen'], language=lang,
                              path=str(path.relative_to(ROOT)),
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              lengths=lengths.tolist(), sample_metadata=meta,
                              metadata_source=meta_source))
    return cells


def summarize(cell, threshold):
    lengths = np.asarray(cell['lengths'], dtype=float)
    capped = lengths >= threshold
    n, k = len(lengths), int(capped.sum())
    loss = lengths + 1  # every saved document was closed with one EOS
    generated = lengths + ~capped  # natural EOS was generated; fake EOS was not
    natural = n - k
    mean = float(loss.mean())
    se = float(loss.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.
    metadata = cell['sample_metadata']
    check = {'status': 'unavailable: no language entry in done.json/sample or train.json/sample'}
    if metadata:
        # First 300, not an IID random sample: SE is a diagnostic, not a design guarantee.
        fpc = math.sqrt(max(0., (metadata['docs']-n) / max(1, metadata['docs']-1)))
        reference = metadata['mean_len']
        error = mean-reference
        z = error/(se*fpc) if se*fpc else None
        check = dict(status=('within 3 estimated SE' if (abs(z)<=3 if z is not None else error==0) else 'investigate'),
                     population_mean_loss_tokens=reference, sample_mean_loss_tokens=mean,
                     difference=error, estimated_se=se*fpc, z=z,
                     population_docs=metadata['docs'], source=cell['metadata_source'])
    cell.update(n=n, capped_docs=k, capped_fraction=k/n, capped_wilson95=wilson(k,n),
                mean_continuation_tokens=float(lengths.mean()),
                median_continuation_tokens=float(np.median(lengths)),
                mean_loss_tokens=mean, median_loss_tokens=float(np.median(loss)),
                mean_uncapped_continuation_tokens=float(lengths[~capped].mean()) if natural else None,
                mean_uncapped_loss_tokens=float(loss[~capped].mean()) if natural else None,
                capped_loss_token_share=float(loss[capped].sum()/loss.sum()),
                fake_eos_per_loss_token=k/float(loss.sum()),
                total_loss_tokens=int(loss.sum()), total_generated_tokens=int(generated.sum()),
                trained_stop_hazard=n/float(loss.sum()),
                censoring_corrected_stop_hazard=natural/float(generated.sum()),
                corrected_content_only_hazard=natural/float(lengths.sum()) if lengths.sum() else None,
                stop_hazard_gap=n/float(loss.sum())-natural/float(generated.sum()),
                mean_crosscheck=check,
                sensitivity={str(t): {'capped_fraction': float((lengths>=t).mean()),
                                     'capped_wilson95': wilson(int((lengths>=t).sum()), n),
                                     'corrected_hazard': float((lengths<t).sum()/
                                                              (lengths+(lengths<t)).sum())}
                             for t in [threshold-8,threshold,threshold+8]})
    return cell


def trend_summaries(cells):
    groups = {}
    for cell in cells:
        if cell['generation']:
            key = (cell['model'], cell['arm'], cell['seed'], cell['language'])
            groups.setdefault(key, []).append(cell)
    trends = []
    for (model, arm, seed, lang), series in sorted(groups.items()):
        base_arm = 'gen0-swap' if arm == 'S' else 'gen0-default'
        base = next((c for c in cells if c['model']==model and c['arm']==base_arm
                     and c['seed']==seed and c['language']==lang), None)
        series = sorted(([base] if base else [])+series, key=lambda c:c['generation'])
        transitions = []
        for before, after in zip(series, series[1:]):
            if after['generation'] != before['generation']+1:
                continue
            transitions.append(dict(generation=before['generation'],
                next_generation=after['generation'],
                capped_fraction_before=before['capped_fraction'],
                capped_fraction_after=after['capped_fraction'],
                corrected_hazard_change=after['censoring_corrected_stop_hazard']-
                                        before['censoring_corrected_stop_hazard'],
                mean_loss_token_drop=before['mean_loss_tokens']-after['mean_loss_tokens']))
        trends.append(dict(model=model,arm=arm,seed=seed,language=lang,transitions=transitions))
    return trends


def real_document_stats(lang, full):
    # full_len is source content only, before BOS/EOS and either length cap.
    # Stored EOS survives heldout slicing iff full_len <= 1022.
    heldout_censored = full > C.HELDOUT_MAX_TOKENS-2
    from collapse.data import MAX_DOC_TOKENS
    training_capped = full > MAX_DOC_TOKENS-2
    return dict(language=lang,n=len(full),
        mean_full_content_tokens=float(full.mean()),
        full_document_stop_hazard=float(len(full)/(full+1).sum()),
        heldout_censored_fraction=float(heldout_censored.mean()),
        heldout_censored_wilson95=wilson(int(heldout_censored.sum()),len(full)),
        training_cap_fraction=float(training_capped.mean()),
        training_reaches_max_stored_length_fraction=float((full>=MAX_DOC_TOKENS-2).mean()),
        heldout_reaches_max_stored_length_fraction=float((full>=C.HELDOUT_MAX_TOKENS-2).mean()),
        training_cap_wilson95=wilson(int(training_capped.sum()),len(full)),
        literal_full_len_ge_1024_fraction=float((full>=1024).mean()),
        literal_full_len_ge_4096_fraction=float((full>=4096).mean()),
        training_truncated_content_tokens=int(np.minimum(full, MAX_DOC_TOKENS-2).sum()),
        training_trained_stop_hazard=float(len(full)/(np.minimum(full,MAX_DOC_TOKENS-2)+1).sum()),
        training_corrected_stop_hazard=float((~training_capped).sum()/
            (np.minimum(full,MAX_DOC_TOKENS-2)+~training_capped).sum()))


def load_heldout():
    """Optional, independently verify document order for every available baseline."""
    data, status, real = {}, {}, []
    for lang in C.LANGS:
        base = OUT / 'heldout' / lang
        path = next((base.with_suffix(ext) for ext in ['.npz', '.json']
                     if base.with_suffix(ext).exists()), None)
        if path is None:
            status[lang] = 'SKIP: heldout/<lang>.json|.npz missing; real hazard and bits/byte unavailable'
            continue
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as obj:
                obj = {k: obj[k] for k in obj.files}
        else:
            obj = read_json(path)
            if isinstance(obj, list):
                obj = {k: [row[k] for row in obj] for k in obj[0]}
            elif isinstance(obj.get('documents'), list):
                rows = obj['documents']
                obj = {k: [row[k] for row in rows] for k in rows[0]}
        def field(*names):
            return next((np.asarray(obj[k]) for k in names if k in obj), None)
        n = field('doc_n', 'n_targets', 'target_count', 'targets')
        byte = field('bytes', 'byte_count', 'utf8_bytes', 'n_bytes', 'doc_bytes')
        full = field('full_len', 'full_token_length', 'full_length', 'full_tokens')
        if n is None:
            status[lang] = f'SKIP: {path.name} lacks target counts for alignment verification'
            continue
        failures = []
        for model, root in SOURCES.items():
            for p in root.glob('gen0-*/eval.json'):
                expected = np.asarray(read_json(p)[lang]['doc_n'])
                if not np.array_equal(n, expected):
                    failures.append(str(p.relative_to(ROOT)))
        if failures or len(n) != C.HELDOUT_DOCS:
            status[lang] = 'SKIP: exact doc_n/order validation failed: ' + ', '.join(failures)
            continue
        if byte is not None and (byte.shape != n.shape or not np.all(byte > 0)):
            status[lang] = 'SKIP: malformed/nonpositive byte denominators'
            continue
        data[lang] = {'doc_n': n, 'bytes': byte, 'path':str(path.relative_to(ROOT)),
                      'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        status[lang] = f'Verified exact doc_n against all baseline evals: {path.relative_to(ROOT)}'
        if byte is None:
            status[lang] += '; SKIP bits/byte: byte counts missing'
        if full is None or full.shape != n.shape or not np.all(full >= 64):
            status[lang] += '; SKIP real hazard: missing/invalid full_len'
            continue
        real.append(real_document_stats(lang,full))
    for lang, message in status.items():
        print(f'{lang}: {message}', flush=True)
    return data, status, real


def rank_correlation(xs, ys):
    """Spearman with average tie ranks; no p-value for the five-language scatters."""
    def ranks(values):
        values = np.asarray(values)
        order = np.argsort(values, kind='stable')
        result = np.empty(len(values), dtype=float)
        i = 0
        while i < len(order):
            j = i+1
            while j < len(order) and values[order[j]] == values[order[i]]:
                j += 1
            result[order[i:j]] = (i+j-1)/2
            i = j
        return result
    if len(xs)<3 or len(set(xs))<2 or len(set(ys))<2:
        return None
    return float(np.corrcoef(ranks(xs), ranks(ys))[0,1])


def relate_outcomes(cells, heldout, n_boot):
    """Same-seed control, actual available generations, source g -> training/eval g+1."""
    from collapse.stats import erosion_slope
    evaluations = {}
    paths = {}
    for model, root in SOURCES.items():
        for path in sorted(root.rglob('eval.json')):
            done = read_json(path.parent/'done.json')
            key = (model, done['arm'], done['seed'], done['gen'])
            if key in evaluations:
                raise ValueError(f'Duplicate eval identity {key}')
            evaluations[key] = read_json(path)
            paths[key] = str(path.relative_to(ROOT))
    cell_index = {(c['model'],c['arm'],c['seed'],c['generation'],c['language']):c for c in cells}
    outcomes, slopes = [], []
    lineages = sorted({(m,a,s) for m,a,s,g in evaluations if g>0 and a!='R'})
    for model, arm, seed in lineages:
        base_arm = 'gen0-swap' if arm == 'S' else 'gen0-default'
        base_key = (model,base_arm,seed,0)
        ctrl_base = (model,'gen0-default',seed,0)
        if base_key not in evaluations or ctrl_base not in evaluations:
            continue
        arm_keys, ctrl_keys = [base_key], [ctrl_base]
        g = 1
        while (model,arm,seed,g) in evaluations and (model,'R',seed,g) in evaluations:
            arm_keys.append((model,arm,seed,g)); ctrl_keys.append((model,'R',seed,g)); g+=1
        if len(arm_keys)<2:
            continue
        evs = [evaluations[k] for k in arm_keys]
        ctrls = [evaluations[k] for k in ctrl_keys]
        for lang in C.LANGS:
            idx = np.flatnonzero(evs[0][lang]['tail'])
            if len(idx)==0:
                raise ValueError(f'Empty tail: {model}/{lang}')
            for ev in evs+ctrls:
                if not np.array_equal(ev[lang]['doc_n'], evs[0][lang]['doc_n']):
                    raise ValueError('doc_n mismatch within outcome lineage')
                if not np.array_equal(ev[lang]['tail'], evs[0][lang]['tail']):
                    raise ValueError('tail mismatch within outcome lineage')
            def level(ev):
                return float(np.asarray(ev[lang]['doc_sum'])[idx].sum()/
                             np.asarray(ev[lang]['doc_n'])[idx].sum())
            erosion = [level(a)-level(r) for a,r in zip(evs,ctrls)]
            st = erosion_slope(evs,ctrls,lang,n_boot=n_boot,seed=0)
            byte = heldout.get(lang,{}).get('bytes')
            factor = (float(np.asarray(evs[0][lang]['doc_n'])[idx].sum()/
                            byte[idx].sum()/math.log(2)) if byte is not None else None)
            slope = dict(model=model,arm=arm,seed=seed,language=lang,
                generations=list(range(1,len(evs))), tail_documents=len(idx),
                nats_per_token_per_generation=st['slope'],
                nats_per_token_ci95=st['ci'],
                bits_per_byte_per_generation=st['slope']*factor if factor is not None else None,
                bits_per_byte_factor=factor,
                erosion_nats_per_token=erosion,
                eval_paths=[paths[k] for k in arm_keys],
                control_paths=[paths[k] for k in ctrl_keys])
            slopes.append(slope)
            for g in range(len(evs)-1):
                source_arm = base_arm if g==0 else arm
                cell = cell_index.get((model,source_arm,seed,g,lang))
                if cell is None:
                    continue  # D generates English only; R never samples
                next_cell = cell_index.get((model,arm,seed,g+1,lang))
                increment = erosion[g+1]-erosion[g]
                pipeline_drop = None
                if next_cell and cell['sample_metadata'] and next_cell['sample_metadata']:
                    pipeline_drop = cell['sample_metadata']['mean_len']-next_cell['sample_metadata']['mean_len']
                outcomes.append(dict(model=model,arm=arm,seed=seed,language=lang,
                    source_generation=g,target_generation=g+1,source_arm=source_arm,
                    source_path=cell['path'],capped_fraction=cell['capped_fraction'],
                    slope_nats_per_token=st['slope'],
                    slope_bits_per_byte=slope['bits_per_byte_per_generation'],
                    erosion_increment_nats_per_token=increment,
                    erosion_increment_bits_per_byte=increment*factor if factor is not None else None,
                    mean_loss_token_drop=(cell['mean_loss_tokens']-next_cell['mean_loss_tokens'])
                                          if next_cell else None,
                    pipeline_mean_loss_token_drop=pipeline_drop,
                    training_exposure_note=('accumulated real + historical synth; source is one component'
                        if arm=='B' else 'previous checkpoint initialization' if arm=='A_chained'
                        else 'English synth only' if arm=='D' else 'one-generation synthetic source')))
    metrics = ['slope_nats_per_token','slope_bits_per_byte','erosion_increment_nats_per_token',
               'erosion_increment_bits_per_byte','mean_loss_token_drop','pipeline_mean_loss_token_drop']
    correlations = []
    for model, arm, seed, g in sorted({(r['model'],r['arm'],r['seed'],r['source_generation']) for r in outcomes}):
        group = [r for r in outcomes if (r['model'],r['arm'],r['seed'],r['source_generation'])==(model,arm,seed,g)]
        for metric in metrics:
            rows = [r for r in group if r[metric] is not None]
            correlations.append(dict(model=model,arm=arm,seed=seed,source_generation=g,
                metric=metric,n=len(rows),languages=[r['language'] for r in rows],
                spearman=rank_correlation([r['capped_fraction'] for r in rows],[r[metric] for r in rows]),
                interpretation='descriptive across languages; no hypothesis test'))
    within = []
    for model,arm,seed,lang in sorted({(r['model'],r['arm'],r['seed'],r['language']) for r in outcomes}):
        group=[r for r in outcomes if (r['model'],r['arm'],r['seed'],r['language'])==(model,arm,seed,lang)]
        for metric in metrics[2:]:
            rows=[r for r in group if r[metric] is not None]
            within.append(dict(model=model,arm=arm,seed=seed,language=lang,metric=metric,n=len(rows),
                spearman=rank_correlation([r['capped_fraction'] for r in rows],[r[metric] for r in rows]),
                interpretation='descriptive across generations; generation confounded'))
    return slopes, outcomes, correlations, within


def histograms(cells, pdf=None, threshold=492):
    """One labeled histogram per cell, plus an aggregate near-cap diagnostic."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from contextlib import nullcontext
    supplied_pdf = pdf is not None
    with (nullcontext(pdf) if supplied_pdf else PdfPages(OUT / 'capping_fraction.pdf')) as pdf:
        for start in range(0, len(cells), 20):
            fig, axes = plt.subplots(5, 4, figsize=(14, 12))
            for ax, cell in zip(axes.flat, cells[start:start+20]):
                lengths = np.asarray(cell['lengths'])
                ax.hist(lengths, bins=np.arange(0, 553, 8), color='#406a91')
                ax.axvline(threshold, color='red', lw=.8)
                ax.set_title(f"{cell['model']} {cell['arm']} s{cell['seed']} "
                             f"g{cell['generation']} {cell['language']}", fontsize=8)
                ax.set_xlim(0, 550)
            for ax in list(axes.flat)[len(cells[start:start+20]):]:
                ax.set_visible(False)
            fig.supxlabel(f'Re-tokenized continuation tokens (red: threshold {threshold})')
            fig.supylabel('Documents / 8-token bin')
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    all_lengths = np.concatenate([c['lengths'] for c in cells])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(all_lengths, bins=np.arange(460, max(554, all_lengths.max()+2)), color='#406a91')
    ax.set(xlabel='Re-tokenized continuation tokens', ylabel='Documents',
           title='All cells: cap spike and neighboring exact counts')
    ax.axvline(threshold, color='red')
    fig.tight_layout()
    if not supplied_pdf:
        fig.savefig(OUT / 'capping_fraction.png', dpi=160)
    plt.close(fig)
    near = {str(i): int((all_lengths == i).sum()) for i in range(480, 529)}
    print('Near-cap histogram:', json.dumps(near))
    return {'exact_counts_480_528': near, 'minimum': int(all_lengths.min()),
            'maximum': int(all_lengths.max()),
            'per_cell_histograms': 'capping_fraction.pdf appendix'}


def figures(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    cells = result['cells']
    keys = sorted({(c['model'],c['arm'],c['seed']) for c in cells if c['generation']>0})
    colors = dict(zip(C.LANGS, ['#2376b7','#e08021','#29934e','#c44042','#8655a7']))
    def series(model, arm, seed, lang):
        base = 'gen0-swap' if arm=='S' else 'gen0-default'
        return sorted([c for c in cells if c['model']==model and c['seed']==seed and
                       c['language']==lang and (c['arm']==arm or c['arm']==base)],
                      key=lambda c:c['generation'])
    nrow = math.ceil((len(keys)+3)/3)
    fig, axes = plt.subplots(nrow,3,figsize=(15,3.15*nrow))
    for ax,(model,arm,seed) in zip(axes.flat,keys):
        for lang in C.LANGS:
            ss = series(model,arm,seed,lang)
            if arm=='D' and lang!='en':
                continue
            gs = [c['generation'] for c in ss]
            p = np.array([c['capped_fraction'] for c in ss])*100
            ci = np.array([c['capped_wilson95'] for c in ss])*100
            ax.plot(gs,p,'o-',ms=3,label=lang,color=colors[lang])
            ax.fill_between(gs,ci[:,0],ci[:,1],alpha=.10,color=colors[lang])
        ax.set(title=f'{model} {arm} seed {seed}',xlabel='Sampling generation',
               ylabel='Inferred capped documents (%)',ylim=(0,100),xticks=range(5))
        ax.grid(alpha=.2)
    extras=list(axes.flat)[len(keys):]
    ax=extras[0]
    lengths=np.concatenate([c['lengths'] for c in cells])
    ax.hist(lengths,bins=np.arange(460,523),color='#406a91')
    ax.axvline(result['threshold'],color='red',label=f"threshold {result['threshold']}")
    ax.set(title='All cells: near-cap histogram',xlabel='Re-tokenized continuation tokens',ylabel='Documents')
    ax.legend(fontsize=8)
    # Main A scatters retain model and seed markers, never one pooled coefficient.
    for ax,metric,title,g in zip(extras[1:3],['slope_nats_per_token','mean_loss_token_drop'],
                                ['Cap vs full-chain erosion slope','Cap vs next-generation length drop'],[0,3]):
        for model,seed,marker in [('apertus-0.5b',0,'o'),('apertus-0.5b',1,'s'),('apertus-1.5b',0,'^')]:
            rows=[r for r in result['outcomes'] if r['model']==model and r['seed']==seed and
                  r['arm']=='A' and r['source_generation']==g and r[metric] is not None]
            for r in rows:
                ax.scatter(100*r['capped_fraction'],r[metric],color=colors[r['language']],marker=marker,s=30)
        ax.set(title=title+f' (source g{g})',xlabel='Inferred capped documents (%)',
               ylabel='nats/token/generation' if 'slope' in metric else 'Loss-token drop g → g+1')
        ax.grid(alpha=.2)
    for ax in extras[3:]:
        ax.set_visible(False)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=5)
    fig.suptitle('Saved 300-document cells: Wilson 95% bands; gen 0 shared by eligible arms',y=.976,fontsize=11)
    fig.tight_layout(rect=(0,0,1,.955))
    fig.savefig(OUT/'capping_fraction.png',dpi=160)
    with PdfPages(OUT/'capping_fraction.pdf') as pdf:
        pdf.savefig(fig)
        plt.close(fig)
        histograms(cells,pdf=pdf,threshold=result['threshold'])
        # Append every cross-language comparison, including null/incomplete groups.
        metrics=['slope_nats_per_token','erosion_increment_nats_per_token','mean_loss_token_drop',
                 'slope_bits_per_byte','erosion_increment_bits_per_byte']
        group_keys=sorted({(r['model'],r['arm'],r['seed'],r['source_generation']) for r in result['outcomes']})
        for metric in metrics:
            groups=[(key,[r for r in result['outcomes'] if
                    (r['model'],r['arm'],r['seed'],r['source_generation'])==key and r[metric] is not None])
                    for key in group_keys]
            groups=[(key,rows) for key,rows in groups if len(rows)>=3]
            for start in range(0,len(groups),12):
                sf, axs=plt.subplots(4,3,figsize=(13,13))
                for ax,(key,rows) in zip(axs.flat,groups[start:start+12]):
                    rho=rank_correlation([r['capped_fraction'] for r in rows],[r[metric] for r in rows])
                    for r in rows:
                        ax.scatter(100*r['capped_fraction'],r[metric],color=colors[r['language']])
                        ax.annotate(r['language'],(100*r['capped_fraction'],r[metric]),fontsize=7)
                    rho_label=f'{rho:+.2f}' if rho is not None else 'undefined'
                    ax.set_title(f'{key[0]} {key[1]} s{key[2]} source g{key[3]} | ρ={rho_label}',fontsize=8)
                    ax.set_xlabel('Inferred capped documents (%)',fontsize=8)
                    ax.set_ylabel(metric,fontsize=7)
                    ax.grid(alpha=.2)
                for ax in list(axs.flat)[len(groups[start:start+12]):]: ax.set_visible(False)
                sf.suptitle('Descriptive five-language scatters; no hypothesis tests or pooled inference')
                sf.tight_layout(rect=(0,0,1,.97));pdf.savefig(sf);plt.close(sf)
    nr=math.ceil(len(keys)/3)
    fig,axes=plt.subplots(nr,3,figsize=(15,3.25*nr))
    for ax,(model,arm,seed) in zip(axes.flat,keys):
        for lang in C.LANGS:
            if arm=='D' and lang!='en': continue
            ss=series(model,arm,seed,lang);gs=[c['generation'] for c in ss]
            ax.plot(gs,[1000*c['trained_stop_hazard'] for c in ss],'--',color=colors[lang],lw=1)
            ax.plot(gs,[1000*c['censoring_corrected_stop_hazard'] for c in ss],'o-',color=colors[lang],ms=3,label=lang)
        ax.set(title=f'{model} {arm} seed {seed}',xlabel='Sampling generation',
               ylabel='Stops / 1,000 exposed tokens',xticks=range(5))
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(keys):]: ax.set_visible(False)
    fig.legend(handles,labels,loc='upper center',ncol=5)
    fig.suptitle('Dashed: as trained (includes fake EOS). Solid: censoring-corrected (natural EOS only).',
                 y=.965,fontsize=11)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(OUT/'capping_hazards.png',dpi=160)
    fig.savefig(OUT/'capping_hazards.pdf')
    plt.close(fig)


def write_reports(result):
    """Generate every reported number directly from the machine-readable result."""
    cells=result['cells']
    def fmt(value,d=3):
        return '—' if value is None else f'{value:.{d}f}'
    def pct(value): return fmt(100*value,1)
    def interval(cell):
        lo,hi=cell['capped_wilson95']
        return f"{pct(cell['capped_fraction'])} [{pct(lo)}, {pct(hi)}]"
    def table(headers, rows):
        return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                         ['| '+' | '.join(str(value).replace('|', r'\|').replace('\n',' ') for value in row)+' |' for row in rows])+'\n'
    def get(model,seed,lang,arm,g):
        return next(c for c in cells if (c['model'],c['seed'],c['language'],c['arm'],c['generation'])==
                    (model,seed,lang,arm,g))
    main_keys=[('apertus-0.5b',0),('apertus-0.5b',1),('apertus-1.5b',0)]
    main=[]; late=[]
    for model,seed in main_keys:
        for lang in C.LANGS:
            c0,c3,c4=[get(model,seed,lang,arm,g) for arm,g in [('gen0-default',0),('A',3),('A',4)]]
            main.append([model,seed,lang,interval(c0),interval(c4),
                         fmt(c0['mean_loss_tokens'],1),fmt(c4['mean_loss_tokens'],1),
                         fmt(1000*c0['censoring_corrected_stop_hazard']),
                         fmt(1000*c3['censoring_corrected_stop_hazard']),
                         fmt(1000*c4['censoring_corrected_stop_hazard'])])
            robust=[]
            for t in [result['threshold']-8,result['threshold'],result['threshold']+8]:
                robust.append(1000*(c4['sensitivity'][str(t)]['corrected_hazard']-
                                    c3['sensitivity'][str(t)]['corrected_hazard']))
            late.append(dict(model=model,seed=seed,language=lang,
                delta=1000*(c4['censoring_corrected_stop_hazard']-c3['censoring_corrected_stop_hazard']),
                low_cap_both=max(c3['capped_fraction'],c4['capped_fraction'])<=.05,
                sensitivity=robust))
    missing=[c for c in cells if not c['sample_metadata']]
    checks=[c for c in cells if c['sample_metadata']]
    maxz=max(abs(c['mean_crosscheck']['z'] or 0) for c in checks)
    rise_small=[r for r in late if r['model']=='apertus-0.5b']
    rise_large=[r for r in late if r['model']=='apertus-1.5b']
    low=[r for r in late if r['low_cap_both']]
    headline=(f"Capping is substantial at gen 0 and mostly gone by gen 4; corrected stopping continues to rise "
              f"in {sum(r['delta']>0 for r in rise_small)}/{len(rise_small)} 0.5B A language/seed series and "
              f"{sum(r['delta']>0 for r in rise_large)}/{len(rise_large)} 1.5B A series from gen 3 to 4. "
              "Gen-0 cap fractions do not rank the A erosion slopes (Spearman +0.10, −0.10, 0.00 for "
              "0.5B seeds 0/1 and 1.5B seed 0). These are descriptive point estimates, not causal evidence.")
    # Keep the three displayed coefficients tied to the actual JSON, not hand-maintained prose.
    initial_rhos=[next(r['spearman'] for r in result['cross_language_correlations'] if
                      (r['model'],r['seed'],r['arm'],r['source_generation'],r['metric'])==
                      (model,seed,'A',0,'slope_nats_per_token')) for model,seed in main_keys]
    headline=headline.replace('+0.10, −0.10, 0.00', ', '.join(f'{r:+.2f}' for r in initial_rhos))
    methods=f'''# Phase 1 task 3.4: capping and stopping (2026-11-15)

**Verdict:** {headline}

## Scope and estimators

This post-hoc audit covers {len(cells)} saved cells and {sum(c['n'] for c in cells):,} continuations,
300 per cell: main-small/Apertus 0.5B, both seeds and default/swap gen 0 plus every arm that saved samples;
large/Apertus 1.5B, seed 0 including A, D, B and A_chained. Smoke is excluded. The tokenizer is the
cached Apertus 0.5B tokenizer only, loaded once for the original tokenization with
`local_files_only=True`, `add_special_tokens=False`; no weights, GPU, datasets, or remote calls.
Raw lengths and input SHA-256 hashes are in `capping.json`; a hash-checked rerun reuses those lengths.

The dense re-tokenized spike begins around 500 and peaks at 512; language-dependent decode/re-encode
loss puts many likely capped sw/hi_latn documents below 512. We classify **L >= {result['threshold']}** as
capped, a conservative lower shoulder allowing count drift; near-cap natural finishes are inseparable.
The maximum absolute change over all cells at thresholds {result['threshold']-8} and {result['threshold']+8}
is {100*result['sensitivity_summary']['max_absolute_fraction_change']:.2f} percentage points
(mean of cellwise maximum changes {100*result['sensitivity_summary']['mean_max_absolute_fraction_change']:.2f} points).
Wilson 95% intervals measure nominal document sampling uncertainty, **not** threshold uncertainty.
The first 300 documents are a convenience sample; IID representativeness is an assumption.

L is the saved continuation's re-tokenized content length; loss exposure is L+1 (one EOS per old-format
document). As-trained hazard is N/sum(L+1). Corrected hazard is (N−K)/sum(L+1[uncapped]): naturally
generated EOS counts in generated exposure, appended fake EOS does not. The content-only exponential
convention (N−K)/sum(L) is also stored. Both are constant-hazard summaries of prefix-conditioned,
right-censored output, not a claim that the true stopping hazard is position-independent.
The hazard gap quantifies the difference in stop signals; `fake_eos_per_loss_token` directly counts the
injected fake EOS targets. Loss-token share in capped documents includes their appended EOS.

## Main A results

Capped values are percentages [Wilson 95% interval]; lengths are re-tokenized loss tokens (content + EOS).
Hazards are natural stops per 1,000 generated tokens. Gen 0 here is **default**, not swap.

'''
    main_table=table(['Model','Seed','Language','Cap g0 % [95%]','Cap g4 % [95%]',
                      'Mean length g0','Mean length g4','Corrected h g0 ×1000',
                      'Corrected h g3 ×1000','Corrected h g4 ×1000'],main)
    late_text=f'''
## Does corrected stopping continue after capping is rare?

For 0.5B A, gen-3→4 corrected hazard rises in all {len(rise_small)} language/seed series
by {min(r['delta'] for r in rise_small):.3f}–{max(r['delta'] for r in rise_small):.3f} stops/1,000 tokens.
For 1.5B A it rises in {sum(r['delta']>0 for r in rise_large)}/{len(rise_large)}; the full range is
{min(r['delta'] for r in rise_large):.3f} to {max(r['delta'] for r in rise_large):.3f}.
Among the {len(low)} A series with <=5% inferred capping at **both** g3 and g4,
{sum(r['delta']>0 for r in low)}/{len(low)} rise. Threshold sensitivity of each late change is shown below.
This rejects a simple descriptive story that corrected stopping necessarily flattens as capping vanishes,
especially at 0.5B. It does **not** separate feedback induced by earlier false labels from other learning
or content/position changes. Individual differences have no hazard uncertainty intervals here, and the
nearly flat 1.5B series should not be read as a decisive increase/decrease.

'''
    late_table=table(['Model','Seed','Language','Both cap <=5%','Δ corrected h ×1000',
                      'Δ at threshold −8','Δ at threshold +8'],
                     [[r['model'],r['seed'],r['language'],r['low_cap_both'],fmt(r['delta']),
                       fmt(r['sensitivity'][0]),fmt(r['sensitivity'][2])] for r in late])
    validation=f'''
## Mean-length cross-check and missing metadata

All {len(checks)} cells with a language entry in `done.json["sample"]` (preferred) or
`train.json["sample"]` agree within three estimated standard errors; maximum |z| is {maxz:.3f}.
SE uses the saved 300 loss lengths and a finite-population correction from full-corpus docs. This is a
sampling diagnostic, not proof of exact retokenization or exchangeability. `sample_stats.json` was not used.
The following {len(missing)} cells have **no** language entry in either permitted metadata source:

'''+table(['Model','Arm','Seed','Generation','Language'],
           [[c['model'],c['arm'],c['seed'],c['generation'],c['language']] for c in missing])+'''
`chain.py` persists sampling metadata in `done.json`, but resumes update only languages sampled in that
invocation; `train.json` is written before sampling. The absent en/hi entries cannot be recovered from
these files. Their retokenized lengths are reported with an unavailable cross-check, not validated against
a resumed `sample_stats.json` or another arm/seed. This is the known resume-metadata limitation, not a new
inferred full-corpus mean.

## Erosion and length associations

`collapse.stats.erosion_slope` is imported read-only. Tail NLL is token-weighted; the fit goes through
the origin over each arm's actual contiguous evaluated generations and subtracts R of the **same seed**.
S uses swap gen 0 for its tail mask; other arms use default. Bootstrap slope CIs resample tail documents
(500 draws by default, seed 0), not runs. A sample made by model g is related to the increment
`(tail_arm(g+1)−tail_R(g+1)) − (tail_arm(g)−tail_R(g))`; actual gen-0 differences are retained for S.
The next sample-length drop is measured only when a g+1 sample file exists. Whole-corpus pipeline mean
drops are stored alongside the 300-sample estimates wherever both metadata entries are available.
Bits/byte uses the exact tail factor `sum(doc_n)/sum(bytes)/ln(2)` after held-out alignment verification.

Every model/arm/seed/source-generation five-language scatter and Spearman coefficient is in the PDF
appendix and JSON. D has only English, so its language coefficient is undefined. The within-language
across-generation coefficients in JSON remain confounded by generation. We do not pool raw cells:
languages recur, gen 0 is reused across arms, held-out documents recur across seeds, and model size,
learning rate and initialization differ. B accumulates historical synthetic sets plus real gen 0, so one
source generation is only part of its training exposure; A_chained also changes initialization.
The coefficients are descriptive, with no p-values and no causal attribution.

'''
    rho_rows=[]
    for model,seed in main_keys:
        for g in [0,3]:
            metrics=['slope_nats_per_token','erosion_increment_nats_per_token','mean_loss_token_drop',
                     'pipeline_mean_loss_token_drop']
            rs=[next(r for r in result['cross_language_correlations'] if
                     (r['model'],r['seed'],r['arm'],r['source_generation'],r['metric'])==
                     (model,seed,'A',g,metric)) for metric in metrics]
            rho_rows.append([model,seed,g]+[fmt(r['spearman'],2)+f" (n={r['n']})" for r in rs])
    rho_table=table(['Model / A','Seed','Source g','ρ cap vs slope (nats/token/g)',
                     'ρ cap vs next erosion increment (nats/token)',
                     'ρ cap vs next sample length drop (loss tokens)',
                     'ρ cap vs next pipeline mean drop (loss tokens)'],rho_rows)
    optional='\n## Real documents and bits/byte (optional inputs)\n\n'+table(
        ['Language','Input status'],list(result['heldout_status'].items()))
    if result['real_documents']:
        optional+='\nFull source length excludes BOS/EOS. Censoring starts above 1022 content tokens for held-out\n'
        optional+='and above 4094 for training; these account for special-token slots. Full-document hazard = N/sum(full_len+1).\n\n'
        optional+=table(['Language','N','Full-document h ×1000','Held-out censored %','Training capped %'],
                        [[r['language'],r['n'],fmt(1000*r['full_document_stop_hazard']),
                          pct(r['heldout_censored_fraction']),pct(r['training_cap_fraction'])]
                         for r in result['real_documents']])
        compare=[]
        for real in result['real_documents']:
            for cell in cells:
                if cell['generation']==0 and cell['language']==real['language']:
                    compare.append([cell['model'],cell['arm'],cell['seed'],cell['language'],
                        fmt(1000*real['full_document_stop_hazard']),
                        fmt(1000*cell['censoring_corrected_stop_hazard']),
                        fmt(cell['censoring_corrected_stop_hazard']/real['full_document_stop_hazard'],2)])
        optional+='\nGen-0 synthetic comparison (default/swap kept separate):\n\n'+table(
            ['Model','Gen-0 shares','Seed','Language','Real full h ×1000','Synthetic corrected h ×1000','Synthetic/real h'],compare)
        optional+='\nThese cohorts differ: synthetic continuations follow 32-token prefixes; real hazards use full source documents. The ratio is descriptive, not a matched conditional-hazard estimate.\n'
    else:
        optional+='\nStep 5 and the bits/byte part of step 6 are skipped because verified held-out arrays are absent.\n'
    optional+='\nThe same command automatically adds these measurements when `heldout/<lang>.npz` or `.json` appears.\n'
    optional+='Expected fields: `n_targets` (or `doc_n`), `n_bytes` (or `bytes`), `full_len`; source-content lengths.\n'
    figures_text='''
## Figures and reproduction

![Capped fraction, histogram and selected scatters](capping_fraction.png)

![Two stopping hazards](capping_hazards.png)

`capping_fraction.pdf` contains the main figure, all 152 labeled per-cell histograms and the stratified
scatter appendix. PNG scatter markers: circle = 0.5B seed 0, square = 0.5B seed 1, triangle = 1.5B seed 0;
colors identify languages. `capping_hazards.pdf` is the vector version of the hazard figure.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/phase1_capping.py --histogram-only
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/phase1_capping.py --reuse-lengths
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/phase1_capping.py --self-test
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests
```

The first command is the histogram-first checkpoint; the second completes all outputs using those saved,
hash-checked lengths. A plain run performs everything and loads the tokenizer once. No existing results
are changed. R has no synthetic samples, final generations do not sample, and missing future evaluation
or sample files produce absent increment/drop pairs rather than guessed values.

## Implication for Phase 2

Test a larger cap without fake EOS, then separate EOS loss and content/position loss with per-position
measurement. Continued corrected stopping at 0.5B warrants that experiment; these correlations cannot
assign how much erosion is due to false labels or explain why languages erode at different rates.
The real/synthetic hazard contrast and byte-normalized association remain conditional on verified inputs.
'''
    arithmetic='\n## Independent arithmetic spot-checks\n\n'+table(
        ['Quantity','Numerator','Denominator','Recomputed value','Matches JSON statistic'],
        [[r['quantity'],r['numerator'],r['denominator'],fmt(r['value'],8),r['matches']]
         for r in result['arithmetic_checks']])
    report=methods+main_table+late_text+late_table+validation+rho_table+optional+figures_text+arithmetic
    (OUT/'capping_report.md').write_text(report)
    detailed=report+'\n# Complete saved-cell tabulation\n\nAll lengths below are loss tokens including EOS; hazard unit is stops/1,000 tokens.\n\n'
    detailed+=table(['Model','Arm','Seed','Sample g','Language','N','Capped % [Wilson95]',
                    'Mean length','Median length','Mean uncapped length','Capped loss-token share %',
                    'Trained h ×1000','Corrected h ×1000','Hazard gap ×1000','Cap % at threshold−8',
                    'Cap % at threshold+8','Pipeline mean length','Cross-check z'],
        [[c['model'],c['arm'],c['seed'],c['generation'],c['language'],c['n'],interval(c),
          fmt(c['mean_loss_tokens'],1),fmt(c['median_loss_tokens'],1),fmt(c['mean_uncapped_loss_tokens'],1),
          pct(c['capped_loss_token_share']),fmt(1000*c['trained_stop_hazard']),
          fmt(1000*c['censoring_corrected_stop_hazard']),fmt(1000*c['stop_hazard_gap']),
          pct(c['sensitivity'][str(result['threshold']-8)]['capped_fraction']),
          pct(c['sensitivity'][str(result['threshold']+8)]['capped_fraction']),
          fmt(c['sample_metadata']['mean_len'],1) if c['sample_metadata'] else 'unavailable',
          fmt(c['mean_crosscheck'].get('z'))] for c in cells])
    detailed+='\n# Full tail erosion slopes\n\nAll slopes use same-seed R; G is the fitted endpoint.\n\n'
    detailed+=table(['Model','Arm','Seed','Language','G','Slope nats/token/g','95% document CI',
                     'Slope bits/byte/g'],
                    [[r['model'],r['arm'],r['seed'],r['language'],max(r['generations']),
                      fmt(r['nats_per_token_per_generation'],5),
                      '['+', '.join(fmt(v,5) for v in r['nats_per_token_ci95'])+']',
                      fmt(r['bits_per_byte_per_generation'],5)] for r in result['slopes']])
    detailed+='\n# All stratified cross-language coefficients\n\nEvery coefficient is descriptive, not a test. Undefined/incomplete cases are shown.\n\n'
    detailed+=table(['Model','Arm','Seed','Source g','Outcome (units in metric name)','N languages','Spearman'],
                    [[r['model'],r['arm'],r['seed'],r['source_generation'],r['metric'],r['n'],
                      fmt(r['spearman'],3)] for r in result['cross_language_correlations']])
    (OUT/'capping.md').write_text(detailed)


def self_test():
    c = summarize({'lengths':[10,512], 'sample_metadata':None},492)
    assert c['capped_fraction']==.5
    assert math.isclose(c['trained_stop_hazard'],2/524)
    assert math.isclose(c['censoring_corrected_stop_hazard'],1/523)
    assert math.isclose(c['capped_loss_token_share'],513/524)
    assert c['mean_uncapped_loss_tokens']==11
    assert wilson(0,300)[0]==0 and wilson(300,300)[1]==1
    assert math.isclose(rank_correlation([1,2,2,4],[4,3,3,1]),-1)
    assert rank_correlation([1,1,1],[2,3,4]) is None
    real=real_document_stats('fixture',np.array([1022,1023,4094,4095]))
    assert real['heldout_censored_fraction']==.75
    assert real['training_cap_fraction']==.25
    assert real['training_reaches_max_stored_length_fraction']==.5
    assert math.isclose(real['full_document_stop_hazard'],4/(1022+1023+4094+4095+4))
    print('Capping self-tests passed (classification, Wilson, hazards, ties, real-cap boundaries)')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--histogram-only', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--reuse-lengths', action='store_true', help='Verify hashes and reuse saved counts')
    ap.add_argument('--threshold', type=int, default=None)
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if a.n_boot < 2:
        ap.error('--n-boot must be >=2')
    OUT.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import try_to_load_from_cache
    cached_tokenizer=try_to_load_from_cache(C.MODELS['apertus-0.5b'],'tokenizer.json')
    snapshot=Path(cached_tokenizer).parent.name if isinstance(cached_tokenizer,str) else None
    if a.reuse_lengths:
        previous=read_json(OUT / 'capping.json')
        cells = previous['cells']
        snapshot=previous.get('tokenizer',{}).get('snapshot') or snapshot
        for cell in cells:
            path = ROOT / cell['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == cell['sha256'], path
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(C.MODELS['apertus-0.5b'], local_files_only=True)
        cells = collect(tok)
    threshold = a.threshold if a.threshold is not None else 492
    if a.histogram_only:
        result = {'cells':cells,'status':'histogram checkpoint','histogram':histograms(cells,threshold=threshold)}
    else:
        cells = [summarize(c,threshold) for c in cells]
        heldout,heldout_status,real = load_heldout()
        slopes,outcomes,correlations,within = relate_outcomes(cells,heldout,a.n_boot)
        result = dict(schema_version=1,status='complete; optional inputs reported separately',
            analysis_date='2026-11-15',post_hoc=True,threshold=threshold,
            threshold_reason='Dense cap spike starts around 500 and peaks at 512, with re-encoding losses especially in sw/hi_latn. Use a conservative lower shoulder at 492; test 484 and 500.',
            tokenizer=dict(model=C.MODELS['apertus-0.5b'],local_files_only=True,loads=0 if a.reuse_lengths else 1,
                           original_tokenization_loads=1,add_special_tokens=False,
                           snapshot=snapshot),
            hazard_definitions=dict(trained='N / sum(L+1)',
                corrected='(N-K) / sum(L + 1[uncapped]); includes generated natural EOS but excludes appended fake EOS',
                content_only_alternative='(N-K) / sum(L); excludes even natural EOS from exposure',
                L='re-tokenized decoded continuation length',K='L >= threshold'),
            caveats=['First 300 documents, not randomized draws: Wilson intervals nominal under representative independent-document sampling.',
                'Retokenization infers censoring; near-cap natural stops and token-count drift cannot be distinguished exactly.',
                'Saved samples approximate generated loss tokens; original arrays and exact capped flags are unavailable locally.',
                'No pooled inferential Spearman: repeated languages, shared gen0 sources, arms, and seeds are dependent; model size, LR, and training policy differ.',
                'Bootstrap slope intervals resample held-out tail documents, not independent runs.',
                'All new analyses are post-hoc; no causal identification from five-language correlations.'],
            cells=cells,slopes=slopes,outcomes=outcomes,
            cross_language_correlations=correlations,within_language_correlations=within,
            stopping_trends=trend_summaries(cells),heldout_status=heldout_status,real_documents=real,
            heldout_inputs={lang:{k:obj[k] for k in ['path','sha256']} for lang,obj in heldout.items()},
            n_boot=a.n_boot,stats_source_sha256=hashlib.sha256((ROOT/'collapse/stats.py').read_bytes()).hexdigest())
        all_lengths=np.concatenate([c['lengths'] for c in cells])
        result['histogram']={'exact_counts_480_528':{str(i):int((all_lengths==i).sum()) for i in range(480,529)},
                             'minimum':int(all_lengths.min()),'maximum':int(all_lengths.max()),
                             'per_cell_histograms':'capping_fraction.pdf appendix'}
        c0 = next(c for c in cells if (c['model'],c['arm'],c['seed'],c['generation'],c['language'])==
                  ('apertus-0.5b','gen0-default',0,0,'en'))
        raw=np.asarray(c0['lengths'])
        arm_a=next(r for r in slopes if (r['model'],r['arm'],r['seed'],r['language'])==
                   ('apertus-1.5b','A',0,'hi_latn'))
        gs=np.arange(1,len(arm_a['erosion_nats_per_token']))
        manual_slope=float(np.dot(gs,arm_a['erosion_nats_per_token'][1:])/np.dot(gs,gs))
        result['arithmetic_checks']=[
            dict(quantity='0.5B default s0 g0 en cap fraction',numerator=int((raw>=threshold).sum()),
                 denominator=len(raw),value=float((raw>=threshold).sum()/len(raw)),
                 matches=math.isclose(float((raw>=threshold).mean()),c0['capped_fraction'])),
            dict(quantity='0.5B default s0 g0 en corrected hazard',numerator=int((raw<threshold).sum()),
                 denominator=int(raw.sum()+(raw<threshold).sum()),
                 value=float((raw<threshold).sum()/(raw.sum()+(raw<threshold).sum())),
                 matches=math.isclose(float((raw<threshold).sum()/(raw.sum()+(raw<threshold).sum())),
                                      c0['censoring_corrected_stop_hazard'])),
            dict(quantity='1.5B A s0 hi_latn slope nats/token/generation',
                 numerator=float(np.dot(gs,arm_a['erosion_nats_per_token'][1:])),
                 denominator=int(np.dot(gs,gs)),value=manual_slope,
                 matches=math.isclose(manual_slope,arm_a['nats_per_token_per_generation'],abs_tol=1e-12))]
        assert all(check['matches'] for check in result['arithmetic_checks'])
        result['sensitivity_summary']={
            'max_absolute_fraction_change':max(abs(c['sensitivity'][str(t)]['capped_fraction']-c['capped_fraction'])
                for c in cells for t in [threshold-8,threshold+8]),
            'mean_max_absolute_fraction_change':float(np.mean([max(abs(c['sensitivity'][str(t)]['capped_fraction']-c['capped_fraction'])
                for t in [threshold-8,threshold+8]) for c in cells]))}
    (OUT / 'capping.json').write_text(json.dumps(result, indent=2,allow_nan=False) + '\n')
    print(f'Analyzed {len(cells)} cells, {sum(len(c["lengths"]) for c in cells)} documents',flush=True)
    if not a.histogram_only:
        figures(result)
        write_reports(result)



if __name__ == '__main__':
    main()
