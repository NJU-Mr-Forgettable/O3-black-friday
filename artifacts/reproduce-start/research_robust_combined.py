import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("../review-pr1/scripts").resolve()))
from apply_elasticity import read_base, read_discounts
from o3.elasticity import PriceResponseModel, TIERS
from o3.baseline import price_of, margin_ok
from o3.data import read_skus, read_constraints

batch, data_folder = sys.argv[1], sys.argv[2]
source = Path("data/raw/O3_赢在黑五_资料包")/data_folder
model = PriceResponseModel.load(Path("../review-pr1/artifacts/elasticity")/f"{batch}.json")
dates, demand = read_base(Path("../demand")/f"{batch}.csv", list(model.sku_id))
base_path = Path("artifacts")/f"{batch}-progress-candidate.csv"
tier = np.asarray(TIERS)
starting = np.abs(read_discounts(base_path,list(model.sku_id),dates)[...,None]-tier).argmin(axis=2)
skus_by_id = {row.sku_id:row for row in read_skus(source)}
skus = [skus_by_id[sid] for sid in model.sku_id]
budget = read_constraints(source)["subsidy_budget"]-4000
stock = np.asarray([sku.promo_stock for sku in skus],float)
prices = np.asarray([[price_of(sku.orig_price, d) for d in TIERS] for sku in skus])
legal = np.asarray([[margin_ok(sku,d) for d in TIERS] for sku in skus])
xs = np.stack([model.x_of(np.full(model.n,d)) for d in tier],axis=1)
sub_weights = model.wn/np.bincount(model.sub,model.wn)[model.sub]
order = [np.flatnonzero(model.sub==s) for s in np.unique(model.sub)]
late_weights = np.array([1,1,1,1,1,1.25,1.25])
late = demand*late_weights*(demand.sum(axis=1)/np.sum(demand*late_weights,axis=1))[:,None]
scenarios = np.stack([demand,1.3*demand,late,1.3*late])
contexts = []
for ids in order:
    contexts.append((
        np.arange(len(ids))[None,:,None],xs[ids],prices[ids],model.P0[ids],
        sub_weights[ids][None,:,None],model.beta_sub[model.sub[ids[0]]],
        model.eta_sub[model.sub[ids[0]]],model.e[ids,None]*model.m,
        scenarios[:,None,ids,:],stock[ids][None,None,:,None]
    ))

def evaluate(group,q):
    rows,xs,price,original,w,b,e,s,base,inventory = contexts[group]
    x=xs[rows,q]
    joint=np.sum(w*np.exp(b*x),axis=1,keepdims=True)
    average=np.sum(w*x,axis=1,keepdims=True)
    multiplier=np.exp((b+s)*x+e*average)/joint
    raw=base*multiplier
    prior=np.cumsum(raw,axis=-1)-raw
    sold=np.minimum(raw,np.maximum(inventory-prior,0))
    p=price[rows,q]
    return np.sum((sold*p),axis=(2,3)).T,np.sum(sold*(original[None,:,None]-p),axis=(2,3)).T

def metrics(plan):
    all_metrics=[evaluate(g,plan[ids][None,:,:]) for g,ids in enumerate(order)]
    return (sum(item[0][0] for item in all_metrics),sum(item[1][0] for item in all_metrics))

def solve(guard):
    plan = starting.copy()
    all_spends = metrics(plan)[1]
    if (all_spends[list(guard)] > budget).any():
        choices=[]
        for g,ids in enumerate(order):
            current=plan[ids]
            next_plan=np.maximum(current-1,0)
            gm,sp=evaluate(g,np.stack([current,next_plan]))
            saved=sp[0,list(guard)].sum()-sp[1,list(guard)].sum()
            if saved>0:
                choices.append(((gm[0,0]-gm[1,0])/saved,g,next_plan,sp[1]-sp[0]))
        for _,g,repaired,delta_spend in sorted(choices,key=lambda x:x[0]):
            plan[order[g]]=repaired
            all_spends+=delta_spend
            if (all_spends[list(guard)]<=budget).all():
                break
    assert (all_spends[list(guard)]<=budget).all()
    for reverse in (False,True):
        for g in (range(len(order)-1,-1,-1) if reverse else range(len(order))):
            ids=order[g]
            cell=plan[ids].copy()
            gm,sp=evaluate(g,cell[None,:,:])
            group_gmv=gm[0,0]
            group_spend=sp[0]
            for i in range(len(ids)):
                for day in (range(6,-1,-1) if reverse else range(7)):
                    choices=np.flatnonzero(legal[ids[i]])
                    trials=np.repeat(cell[None,:,:],len(choices),axis=0)
                    trials[:,i,day]=choices
                    gm,sp=evaluate(g,trials)
                    totals=(all_spends-group_spend+sp)[:,list(guard)]
                    ranking=np.where(np.all(totals<=budget+1e-6,axis=1), gm[:,0]-0.10*np.max(sp[:,list(guard)],axis=1),-np.inf)
                    best=ranking.argmax()
                    if not np.isfinite(ranking[best]) or choices[best]==cell[i,day]:
                        continue
                    all_spends+=sp[best]-group_spend
                    cell=trials[best]
                    group_gmv=gm[best,0]
                    group_spend=sp[best]
            plan[ids]=cell
    assert legal[np.arange(model.n)[:,None],plan].all()
    assert (metrics(plan)[1][list(guard)]<=budget+1e-4).all()
    return plan

def record(plan,label):
    gmv,spend=metrics(plan)
    print(batch,label,"model GMV",np.round(gmv,2),"model subsidy",np.round(spend,2),flush=True)
    if label == "robust-combined":
        with (Path("artifacts")/f"{batch}-research-{label}.csv").open("w",newline="",encoding="utf-8") as out:
            writer=csv.writer(out)
            writer.writerow(("sku_id","date","discount"))
            writer.writerows((sid,day,f"{tier[plan[i,t]]:.1f}") for i,sid in enumerate(model.sku_id) for t,day in enumerate(dates))
record(starting,"original")
record(solve((0,1,2,3)),"robust-combined")
