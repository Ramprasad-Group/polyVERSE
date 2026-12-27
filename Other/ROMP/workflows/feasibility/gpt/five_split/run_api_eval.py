import argparse
import csv
import fcntl
import hashlib
import json
import os
import statistics
from collections import Counter
from pathlib import Path

ROOT = None
OUT = None
CONFIG = None

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight():
    plan = {}
    for seed, spec in CONFIG.items():
        train = ROOT / spec['train']
        test = ROOT / spec['test']
        train_sha, test_sha = digest(train), digest(test)
        exact, strict = spec.get('exact_exclude_lines', []), spec.get('strict_exclude_lines', [])
        for key, actual in [('train_sha256', train_sha), ('test_sha256', test_sha)]:
            if key in spec:
                require(spec[key] == actual, f'seed{seed}: input hash changed')
        require(digest(train) == train_sha, f'seed{seed}: training hash changed')
        require(digest(test) == test_sha, f'seed{seed}: test hash changed')
        rows = []
        for line_id, line in enumerate(test.read_text().splitlines(), 1):
            if not line.strip():
                continue
            msg = json.loads(line)['messages']
            require([m['role'] for m in msg] == ['system','user','assistant'], f'Unexpected messages: seed{seed}:{line_id}')
            label = msg[-1]['content'].strip()
            require(label in ('0','1'), f'Invalid true label: seed{seed}:{line_id}')
            require(msg[1]['content'].startswith('Predict ROMP feasibility for this monomer SMILES:'), 'Unexpected user prompt')
            row = {
                'seed': seed, 'line_id': line_id, 'model': os.environ.get(f'ROMP_GPT_SEED{seed}_MODEL', f'NOT_CONFIGURED_SEED_{seed}'),
                'test_sha256': test_sha, 'train_sha256': train_sha,
                'smiles': msg[1]['content'].split('SMILES:',1)[1].strip(),
                'y_true': int(label), 'canonical_clean': line_id not in exact,
                'strict_clean': line_id not in strict,
            }
            rows.append(row)
            plan[(seed, line_id)] = (row, msg[:-1])
        require(rows and set(r['y_true'] for r in rows) == {0,1}, f'seed{seed}: test must contain both binary classes')
        require(set(exact) <= set(strict) <= {r['line_id'] for r in rows}, f'seed{seed}: invalid masks')
        print(f'seed{seed}: original={len(rows)} canonical={sum(r["canonical_clean"] for r in rows)} strict={sum(r["strict_clean"] for r in rows)}', flush=True)
    require(bool(plan), 'No test samples')

    return plan


def load_saved(path, plan):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row['seed'], row['line_id'])
            require(key in plan and key not in done, f'Invalid or duplicate saved key: {key}')
            require(all(row.get(k)==v for k,v in plan[key][0].items()), f'Saved row does not match audited data: {key}')
            require(row.get('temperature')==0 and row.get('max_tokens')==8, f'Saved settings mismatch: {key}')
            require('y_pred' in row and row['y_pred'] in (0,1,None), f'Invalid saved result: {key}')
            done[key] = row
    return done


def metrics(rows):
    c = Counter((r['y_true'],r['y_pred']) for r in rows)
    tn, fp, fn, tp = (c[0,0],c[0,1],c[1,0],c[1,1])
    div = lambda a,b: a/b if b else 0.0
    r1, r0 = div(tp,tp+fn), div(tn,tn+fp)
    p1, p0 = div(tp,tp+fp), div(tn,tn+fn)
    f1, f0 = div(2*tp,2*tp+fp+fn), div(2*tn,2*tn+fp+fn)
    return dict(n=len(rows),n_active=tp+fn,n_inactive=tn+fp,tn=tn,fp=fp,fn=fn,tp=tp,
                accuracy=div(tp+tn,len(rows)),balanced_accuracy=(r1+r0)/2,
                precision_active=p1,recall_active=r1,f1_active=f1,
                precision_inactive=p0,recall_inactive=r0,f1_inactive=f0,macro_f1=(f1+f0)/2)


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize(done):
    rows = [done[k] for k in sorted(done)]
    write_csv(OUT/'predictions.csv', rows)
    invalid = [r for r in rows if r['y_pred'] not in (0,1)]
    require(not invalid, f'{len(invalid)} invalid outputs; inspect predictions.csv. No metrics produced.')
    results, aggregate = [], []
    for variant in ('original','canonical_clean','strict_clean'):
        values = []
        for seed in CONFIG:
            selected = [r for r in rows if r['seed']==seed and (variant=='original' or r[variant])]
            m = metrics(selected)
            results.append(dict(variant=variant,seed=seed,**m))
            values.append(m)
        for name in ('accuracy','balanced_accuracy','macro_f1','precision_active','recall_active','f1_active','precision_inactive','recall_inactive','f1_inactive'):
            v = [x[name] for x in values]
            aggregate.append(dict(variant=variant,metric=name,mean=statistics.mean(v),sd=statistics.stdev(v),n_splits=len(v)))
    write_csv(OUT/'split_metrics.csv', results)
    write_csv(OUT/'mean_sd.csv', aggregate)
    print('\n===== FIVE-SPLIT RESULTS =====')
    for r in aggregate:
        print(f'{r["variant"]:16s} {r["metric"]:20s} {r["mean"]:.4f} +/- {r["sd"]:.4f}')
    print('EVALUATION_COMPLETE:', OUT)


def main():
    global ROOT, OUT, CONFIG
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True, help='User-created JSON mapping seed to train/test JSONL paths; optional hashes and exclusion line lists')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run',action='store_true',help='Enable API inference (may incur charges)')
    args = parser.parse_args()
    ROOT, OUT = args.root.resolve(), args.out.resolve()
    CONFIG = {int(k): v for k,v in json.loads(args.config.read_text()).items()}
    require(bool(CONFIG), 'No configured splits')
    plan = preflight()
    print('PREFLIGHT_PASS', flush=True)
    if not args.run:
        return
    require(set(CONFIG) == set(range(40,45)), 'Paid five-split inference requires seeds 40–44')
    require(all(os.environ.get(f'ROMP_GPT_SEED{seed}_MODEL') for seed in CONFIG), 'Set all configured ROMP_GPT_SEEDxx_MODEL environment variables before paid inference')
    from openai import OpenAI
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = OUT/'predictions.jsonl'
        done = load_saved(path, plan)
        print(f'Resuming: {len(done)}/{len(plan)} saved',flush=True)
        client = OpenAI(max_retries=0,timeout=90.0) if len(done)<len(plan) else None
        with path.open('a',encoding='utf-8') as f:
            for key,(base,messages) in plan.items():
                if key in done:
                    continue
                response = client.chat.completions.create(model=base['model'],messages=messages,temperature=0,max_tokens=8)
                choice = response.choices[0] if response.choices else None
                raw = (choice.message.content if choice else None) or ''
                answer = raw.strip()
                finish = choice.finish_reason if choice else None
                pred = int(answer) if answer in ('0','1') and finish=='stop' else None
                row = dict(base,temperature=0,max_tokens=8,y_pred=pred,raw_output=raw,finish_reason=finish,response_id=response.id,response_model=response.model)
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
                f.flush()
                os.fsync(f.fileno())
                done[key] = row
                if len(done)%10==0 or len(done)==len(plan) or pred is None:
                    print(f'{len(done)}/{len(plan)} | seed{key[0]} line{key[1]} | prediction={pred}',flush=True)
        summarize(done)


if __name__=='__main__':
    main()
