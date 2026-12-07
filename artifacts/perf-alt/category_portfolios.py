import argparse
import csv
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "artifacts/review-pr1/scripts"))
from apply_elasticity import read_base, read_discounts
from o3.baseline import margin_ok, price_of
from o3.data import read_constraints, read_skus
from o3.elasticity import PriceResponseModel, TIERS


@njit(cache=True)
def measures(plan, own, denomination, weighted_x, prices, discounts, stock):
    n, n_days = plan.shape
    gmvs = np.zeros(own.shape[0])
    spends = np.zeros(own.shape[0])
    concentration = np.empty(n_days)
    for t in range(n_days):
        denom = 0.0
        xbar = 0.0
        for i in range(n):
            k = plan[i,t]
            denom += denomination[i,k]
            xbar += weighted_x[i,k]
        concentration[t] = math.exp(xbar) / denom
    for v in range(own.shape[0]):
        for i in range(n):
            remaining = stock[i]
            for t in range(n_days):
                k = plan[i,t]
                quantity = min(remaining,own[v,i,t,k] * concentration[t])
                gmvs[v] += quantity * prices[i,k]
                spends[v] += quantity * discounts[i,k]
                remaining -= quantity
                if remaining <= 0:
                    break
    return gmvs, spends


@njit(cache=True)
def score(plan, data, quality, penalty, guarded):
    gmv, spend = measures(plan, *data)
    value = np.dot(gmv, quality)
    for k in range(len(guarded)):
        value -= penalty * spend[guarded[k]] / len(guarded)
    return value


@njit(cache=True)
def improve(start, data, quality, penalty, guarded, legal, order, n_passes):
    plan = start.copy()
    value = score(plan,data,quality,penalty,guarded)
    hold = np.empty(7,np.int64)
    best_row = np.empty(7,np.int64)
    for step in range(n_passes):
        previous_value = value
        for ptr in range(len(order)):
            i = order[ptr] if step % 2 == 0 else order[len(order)-1-ptr]
            if step == 0 or step == 3:
                hold[:] = plan[i]
                best_row[:] = hold
                for boundary in (1,3,5,6):
                    for early in range(5):
                        if not legal[i,early]:
                            continue
                        for late in range(5):
                            if not legal[i,late]:
                                continue
                            plan[i,:boundary] = early
                            plan[i,boundary:] = late
                            candidate = score(plan,data,quality,penalty,guarded)
                            if candidate>value+1e-7:
                                best_row[:] = plan[i]
                                value = candidate
                plan[i] = best_row
            for t_ptr in range(7):
                t = 6-t_ptr if (step+ptr)%2 else t_ptr
                fixed = plan[i,t]
                selected = fixed
                for k in range(5):
                    if k==fixed or not legal[i,k]:
                        continue
                    plan[i,t] = k
                    candidate = score(plan,data,quality,penalty,guarded)
                    if candidate>value+1e-7:
                        selected = k
                        value = candidate
                plan[i,t] = selected
        if abs(value-previous_value)<1e-7:
            break
    return plan


def shifted(base, b):
    weight = np.array([1,1,1,1,1,b,b])
    shifted = base*weight
    return shifted * (base.sum(axis=1)/shifted.sum(axis=1))[:,None]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("batch",choices=("development","official"))
    ap.add_argument("--label",default="portfolio")
    ap.add_argument("--guard",choices=("moderate","late","severe"),default="severe")
    ap.add_argument("--model-e-scale",type=float,default=1.0)
    ap.add_argument("--nominal-weight",type=float,default=.55)
    ap.add_argument("--reserve",type=float,default=4000)
    ap.add_argument("--passes",type=int,default=3)
    args=ap.parse_args()
    batch=args.batch
    output=Path(__file__).parent
    source=ROOT/"artifacts/progress-0425c64/data/raw/O3_赢在黑五_资料包"/{"development":"开发自测包","official":"正式盲评包"}[batch]
    model=PriceResponseModel.load(ROOT/f"artifacts/review-pr1/artifacts/elasticity/{batch}.json")
    dates,base=read_base(ROOT/f"artifacts/demand/{batch}.csv",list(model.sku_id))
    ref=read_discounts(ROOT/f"artifacts/progress-0425c64/artifacts/{batch}-verification-elastic20.csv",list(model.sku_id),dates)
    tier=np.asarray(TIERS)
    previous=np.abs(ref[...,None]-tier).argmin(axis=2).astype(np.int64)
    skus_by_id={s.sku_id:s for s in read_skus(source)}
    skus=[skus_by_id[sid] for sid in model.sku_id]
    stock=np.array([s.promo_stock for s in skus],float)
    prices=np.array([[price_of(s.orig_price,d) for d in TIERS] for s in skus])
    subsidy=model.P0[:,None]-prices
    legal=np.array([[margin_ok(s,d) for d in TIERS] for s in skus])
    xs=np.stack([model.x_of(np.full(model.n,d)) for d in tier],axis=1)
    w=model.wn/np.bincount(model.sub,model.wn)[model.sub]
    wx=w[:,None]*xs*model.eta_sub[model.sub,None]
    wd=w[:,None]*np.exp(model.beta_sub[model.sub,None]*xs)
    demands=np.stack([base,base*1.3,shifted(base,1.25)*1.3,shifted(base,1.5)*1.3,shifted(base,1.25)*1.3])
    elasticity=np.array([args.model_e_scale,args.model_e_scale,1.2,1.2,1.3])
    elastic=model.e[:,None]*model.m
    own=demands[:,:,:,None]*np.exp((model.beta_sub[model.sub][None,:,None]+elasticity[:,None,None]*elastic[None,:,:,None].squeeze(-1))[:,:,:,None]*xs[None,:,None,:])
    reserve=float(read_constraints(source)["subsidy_budget"])-args.reserve
    groups=[np.flatnonzero(model.sub==sub) for sub in np.unique(model.sub)]
    # Give the ordinary/high conditions 75% of the objective weight and
    # normalize their scales to keep the other two from dominating.
    quality=np.array([args.nominal_weight,0.,0.,0.,0.])
    quality[1:4]=(1-args.nominal_weight)*np.array([.20,.15,.10])/.45/1.3
    guards={"moderate":np.array([2]),"late":np.array([2,3]),"severe":np.array([2,3,4])}[args.guard]
    total_rep=[]
    all_plans=[]
    all_measures=[]
    all_choice_groups=[]
    begin=perf_counter()
    rng=np.random.default_rng(20261205)
    for gi,ids in enumerate(groups):
        data=(np.ascontiguousarray(own[:,ids]),wd[ids],wx[ids],prices[ids],subsidy[ids],stock[ids])
        init=previous[ids,:]
        sku_order=rng.permutation(len(ids))
        zero=np.zeros_like(init)
        plans=[init,zero]
        warm=init
        for penalty in (.0,.07,.14,.22,.30,.40,.54,.73,1.05):
            candidate=improve(warm,data,quality,penalty,guards,legal[ids],sku_order,args.passes)
            plans.append(candidate)
            warm=candidate
        for penalty in (.08,.22,.4):
            candidate=improve(init,data,quality,penalty,guards,legal[ids],sku_order[::-1],args.passes)
            plans.append(candidate)
        distinct={entry.tobytes():entry for entry in plans}
        all_plans.extend(distinct.values())
        all_measures.extend([measures(entry,*data) for entry in distinct.values()])
        all_choice_groups.extend([gi]*len(distinct))
        total_rep.append(measures(init,*data))
        if gi%10==9:
            print(batch,gi+1,"groups ready",round(perf_counter()-begin,1),flush=True)
    gmvs=np.array([m[0] for m in all_measures])
    spends=np.array([m[1] for m in all_measures])
    labels=np.asarray(all_choice_groups)
    valid_column=np.zeros((len(groups),len(labels)))
    valid_column[labels,np.arange(len(labels))]=1
    source_gm=np.sum([m[0] for m in total_rep],axis=0)
    source_sp=np.sum([m[1] for m in total_rep],axis=0)
    M=len(groups)
    cap=np.ones(len(guards))*reserve
    restrictions=LinearConstraint(
        np.vstack([valid_column,spends[:,guards].T/1000]),
        np.r_[np.ones(M),np.zeros(len(cap))],
        np.r_[np.ones(M),cap/1000],
    )
    outcome=milp(-(gmvs@quality)/1000,integrality=np.ones(len(labels)),
                 bounds=Bounds(np.zeros(len(labels)),np.ones(len(labels))),
                 constraints=restrictions,options={"time_limit":20.0,"mip_rel_gap":0.00005})
    assert outcome.x is not None, outcome.message
    selected=np.flatnonzero(outcome.x>.5)
    plan=np.empty_like(previous)
    for idx in selected:
        plan[groups[labels[idx]]]=all_plans[idx]
    assert np.all(legal[np.arange(model.n)[:,None],plan])
    future=np.sum(gmvs[selected],axis=0)
    future_sp=np.sum(spends[selected],axis=0)
    assert np.all(future_sp[guards]<=cap+1e-3)
    candid=output/f"{batch}-{args.label}.csv"
    with candid.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.writer(handle)
        writer.writerow(("sku_id","date","discount"))
        writer.writerows((sid,d,f"{tier[plan[i,j]]:.1f}") for i,sid in enumerate(model.sku_id) for j,d in enumerate(dates))
    summary={
        "scenario": ["central","volume+30%","volume+30%, late weight 1.25, elastic+20%",
                     "volume+30%, late weight 1.5, elastic+20%","volume+30%, late weight 1.25, elastic+30%"],
        "source_gmv":source_gm.tolist(),"source_subsidy":source_sp.tolist(),
        "candidate_gmv":future.tolist(),"candidate_subsidy":future_sp.tolist(),
        "tier_counts":np.bincount(plan.ravel(),minlength=5).tolist(),
        "guarded_scenarios":guards.tolist(),"budget":reserve,"portfolio_size":len(labels),
        "modified_rows":int(np.count_nonzero(plan!=previous)), "arguments":vars(args),
        "elapsed":perf_counter()-begin,"mip_gap":getattr(outcome,"mip_gap",None),
    }
    (output/f"{batch}-{args.label}-model.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
