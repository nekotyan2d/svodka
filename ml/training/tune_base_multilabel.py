"""Fine-tune a supervised Base checkpoint on multilabel news."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ml.worker import classifier as inference
from ml.worker.classifier import LABELS

from . import CHECKPOINTS_DIR, DATASETS_DIR, RUNS_DIR
from .train_base import SEED, evaluate, read_rows, targets

PARENT = CHECKPOINTS_DIR / "base-stage1"
FOCUS = [LABELS.index(label) for label in ("science","health","technology","politics","society")]


def metrics(truth, predicted):
    results = evaluate(truth,predicted)
    exact = (truth==predicted).all(1)
    multi = truth.sum(1)>1
    results["exact_match"] = float(exact.mean())
    results["multilabel_n"] = int(multi.sum())
    results["multilabel_exact_match"] = float(exact[multi].mean()) if multi.any() else None
    return results


def objective(truth, prediction, groups):
    values=[]
    for mask in groups:
        y,p=truth[mask],prediction[mask]
        tp=(y&p).sum(0)
        f1=2*tp/np.maximum(y.sum(0)+p.sum(0),1)
        multi=y.sum(1)>1
        focus=f1[FOCUS].mean()
        exact=(y[multi]==p[multi]).all(1).mean() if multi.any() else 0
        values.append(.45*f1.mean()+.25*focus+.30*exact)
    return float(np.mean(values))


def calibrate(truth, scores, groups, reference, prior):
    limits=list(reference)
    predicted=scores>=limits
    for _ in range(2):
        for i in FOCUS:
            floor=(truth[:,i]&prior[:,i]).sum()/max(prior[:,i].sum(),1)-.05
            grid=sorted(set(np.arange(.20,.951,.025).tolist()+[reference[i]]))
            options=[]
            for threshold in grid:
                predicted[:,i]=scores[:,i]>=threshold
                calls=predicted[:,i].sum()
                precision=(truth[:,i]&predicted[:,i]).sum()/max(calls,1)
                options.append((precision>=floor and calls>=5,objective(truth,predicted,groups),
                                -abs(threshold-reference[i]),threshold))
            limits[i]=max(options)[-1]
            predicted[:,i]=scores[:,i]>=limits[i]
    return limits,objective(truth,predicted,groups)


def read_data():
    known=sum([read_rows(DATASETS_DIR / f) for f in (
        "categories-v4.jsonl","categories-v5-supplement.jsonl","categories-v6-supplement.jsonl")],[])
    new=read_rows(DATASETS_DIR / "base-multilabel-data.jsonl")
    training=[r for r in known+new if r["split"]=="train" and r["source"]!="synthetic"]
    groups=[
        [r for r in known if r["split"]=="validation" and r["id"]<13001],
        [r for r in known if r["split"]=="validation" and r["id"]>=13001],
        [r for r in new if r["split"]=="validation"],
    ]
    validation=sum(groups,[])
    fresh=[r for r in new if r["split"]=="test"]
    audit=[dict(r,labels=r["reference"]) for r in read_rows(DATASETS_DIR / "audit-1000/sample.jsonl")]
    assert len({r["id"] for r in training+validation+fresh+audit})==len(training+validation+fresh+audit)
    news_urls={r["url"].split("?")[0] for r in fresh+audit}
    assert not news_urls.intersection(r["url"].split("?")[0] for r in training+validation)
    offsets=np.cumsum([0]+[len(g) for g in groups])
    masks=[(np.arange(len(validation))>=start)&(np.arange(len(validation))<end)
           for start,end in zip(offsets[:-1],offsets[1:])]
    return training,validation,masks,{"fresh":fresh,"fresh_mixed":[r for r in fresh if r["cohort"]=="mixed"],"audit":audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=PARENT)
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR / "base-multilabel-next")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    training,validation,groups,tests=read_data()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    base,tokenizer,reference=inference.load(args.base_dir,device)
    val_truth=targets(validation).astype(bool)
    prior_scores=inference.encoder_scores(base,tokenizer,validation)
    original=prior_scores>=reference
    old_scores={k:inference.encoder_scores(base,tokenizer,r) for k,r in tests.items()}
    calibrated,cal_score=calibrate(val_truth,prior_scores,groups,reference,original)
    prior=inference.encoder_scores(base,tokenizer,training)
    anchor=torch.logit(torch.from_numpy(prior).to(device),eps=1e-6)
    del base
    (output/"base-recalibrated.json").write_text(json.dumps(dict(
        labels=LABELS,thresholds=calibrated,weights=str(args.base_dir/"encoder")),indent=2))

    y=torch.tensor(targets(training),device=device)
    best=-1
    history=[]
    for multi_weight in (1.4,2.0):
        torch.manual_seed(SEED)
        model,tokenizer,_=inference.load(args.base_dir,device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=6e-6,fused=device=="cuda")
        rng=np.random.default_rng(SEED)
        weights=torch.tensor([multi_weight if len(r["labels"])>1 else 1. for r in training],device=device)
        for epoch in range(1,args.epochs+1):
            model.train()
            order=rng.permutation(len(training))
            for offset in range(0,len(order),16):
                ids=order[offset:offset+16].tolist()
                inputs=inference.encode(tokenizer,[training[i] for i in ids]).to(device)
                optimizer.zero_grad()
                with torch.autocast(device,dtype=torch.bfloat16,enabled=device=="cuda"):
                    logits=model(**inputs).logits
                    per_row=torch.nn.functional.binary_cross_entropy_with_logits(
                        logits,y[ids],reduction="none").mean(1)
                    loss=(per_row*weights[ids]).mean()+.01*torch.nn.functional.mse_loss(logits,anchor[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                optimizer.step()
            model.eval()
            scores=inference.encoder_scores(model,tokenizer,validation)
            limits, score=calibrate(val_truth,scores,groups,reference,original)
            history.append(dict(epoch=epoch,multi_weight=multi_weight,validation_score=score))
            print(history[-1],flush=True)
            if score>best:
                best=score
                model.save_pretrained(output/"encoder")
                tokenizer.save_pretrained(output/"encoder")
                (output/"encoder.json").write_text(json.dumps(dict(labels=LABELS,thresholds=limits,
                    model_version="rubert-base-multilabel-"+output.name,taxonomy_version="2",max_length=128,
                    learning_rate=6e-6,seed=SEED,base=str(args.base_dir),**history[-1]),indent=2))
        del model

    tuned,tokenizer,tuned_limits=inference.load(output,device)
    report=dict(train=len(training),train_multilabel=sum(len(r["labels"])>1 for r in training),
                validation_sizes=[int(g.sum()) for g in groups],validation_baseline=objective(val_truth,original,groups),
                validation_recalibrated=cal_score,candidates=history,tests={})
    for key,rows in tests.items():
        truth=targets(rows).astype(bool)
        modes={
            "base":old_scores[key]>=reference,
            "recalibrated":old_scores[key]>=calibrated,
            "finetuned":inference.encoder_scores(tuned,tokenizer,rows)>=tuned_limits,
        }
        report["tests"][key]={name:metrics(truth,prediction) for name,prediction in modes.items()}
        cases=[dict(id=r["id"],title=r["title"],expected=r["labels"],
                    **{name:[label for label,b in zip(LABELS,pred[i]) if b] for name,pred in modes.items()})
               for i,r in enumerate(rows)]
        (output/f"{key}-test.jsonl").write_text(
            "".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cases),encoding="utf8")
        print(key,[(name,round(v["macro"],3),round(v["multilabel_exact_match"],3))
                    for name,v in report["tests"][key].items()],flush=True)

    tuned.cpu()
    sample=tests["fresh"][:64]
    inference.encoder_scores(tuned,tokenizer,sample[:2])
    elapsed=[]
    for r in sample:
        start=time.perf_counter()
        inference.encoder_scores(tuned,tokenizer,[r])
        elapsed.append(1000*(time.perf_counter()-start))
    report["cpu"]=dict(n=len(sample),p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)))
    (output/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
