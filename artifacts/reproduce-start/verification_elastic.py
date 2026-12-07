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
scenarios = np.stack([demand,1.3*demand,late,1.3*late,1.3*late,1.3*late])
strength = np.array([1,1,1,1,1.1,1.2])[:,None,None,None]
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
    multiplier=np.exp((b+strength*s[None,None,:,:])*x+e*average)/joint
    raw=base*multiplier
    prior=np.cumsum(raw,axis=-1)-raw
    sold=np.minimum(raw,np.maximum(inventory-prior,0))
    p=price[rows,q]
    return np.sum((sold*p),axis=(2,3)).T,np.sum(sold*(original[None,:,None]-p),axis=(2,3)).T

def metrics(plan):
    all_metrics=[evaluate(g,plan[ids][None,:,:]) for g,ids in enumerate(order)]
    return (sum(item[0][0] for item in all_metrics),sum(item[1][0] for item in all_metrics))


candidate = Path("artifacts")/f"{batch}-verification-balanced-pair.csv"
starting = np.abs(read_discounts(candidate,list(model.sku_id),dates)[...,None]-tier).argmin(axis=2)
baseline_gmv, baseline_subsidy = metrics(starting)
assert baseline_subsidy.size == 6
limit = min(float(baseline_subsidy[:4].max()),budget)
gain_weights = np.r_[np.array([0.40,0.25,0.10,0.25])*baseline_gmv[0]/baseline_gmv[:4],0.0,0.0]

def group_moves(plan, group, pair_enabled, limiting):
    current=plan[order[group]]
    old_gmv, old_spend = evaluate(group,current[None,:,:])
    i,t,choice=np.nonzero(np.broadcast_to(legal[order[group],None,:],(*current.shape,len(tier))) & (np.arange(len(tier)) != current[:,:,None]))
    parts_gmv=[]
    parts_spend=[]
    for begin in range(0,len(i),128):
        sl=slice(begin,begin+128)
        tests=np.broadcast_to(current,(len(i[sl]),*current.shape)).copy()
        tests[np.arange(len(tests)),i[sl],t[sl]]=choice[sl]
        gm,sp=evaluate(group,tests)
        parts_gmv.append(gm-old_gmv)
        parts_spend.append(sp-old_spend)
    if not parts_gmv:
        return [],[],[],[]
    delta_gmv=np.concatenate(parts_gmv) @ gain_weights
    delta_spend=np.concatenate(parts_spend)
    move=[(((group, a, day, value),),gain,spent) for a,day,value,gain,spent in zip(i,t,choice,delta_gmv,delta_spend)]
    if not pair_enabled:
        return move,[],[],[]
    delta=delta_spend[:,limiting]
    ups=np.flatnonzero((delta>1e-7)&(delta_gmv>1e-7))
    downs=np.flatnonzero(delta<-1e-7)

    def shortlist(pool,criterion,n=4):
        return pool[np.argsort(-criterion,kind="stable")[:n]]

    u=np.unique(np.r_[shortlist(ups,delta_gmv[ups]),shortlist(ups,delta_gmv[ups]/delta[ups])])
    v=np.unique(np.r_[shortlist(downs,-delta[downs]),shortlist(downs,delta_gmv[downs]/(-delta[downs]))])
    pairs=[(a,b) for a in u for b in v if (i[a],t[a])!=(i[b],t[b])]
    pair_moves=[]
    if pairs:
        p,q=map(np.asarray,zip(*pairs))
        tests=np.broadcast_to(current,(len(p),*current.shape)).copy()
        cursor=np.arange(len(p))
        tests[cursor,i[p],t[p]]=choice[p]
        tests[cursor,i[q],t[q]]=choice[q]
        gm,sp=evaluate(group,tests)
        pair_moves=[(move[a][0]+move[b][0],gain,spent)
                    for a,b,gain,spent in zip(p,q,(gm-old_gmv) @ gain_weights,sp-old_spend)]
    return move,[move[k] for k in u],[move[k] for k in v],pair_moves

def best_feasible(moves,total_spend,guard):
    positive=[move for move in moves if move[1]>1e-7]
    if not positive:
        return None
    feasible=np.all((np.array([move[2] for move in positive])+total_spend)[:,guard]<=limit+1e-6,axis=1)
    if not feasible.any():
        return None
    ranking=np.where(feasible,[move[1] for move in positive],-np.inf)
    return positive[ranking.argmax()]

def best_cross_group(ups,downs,total_spend,guard):
    if not ups or not downs:
        return None
    up_groups=np.array([m[0][0][0] for m in ups])
    down_groups=np.array([m[0][0][0] for m in downs])
    up_spend=np.array([m[2] for m in ups])
    down_spend=np.array([m[2] for m in downs])
    spending=total_spend+up_spend[:,None,:]+down_spend[None,:,:]
    feasible=np.all(spending[:,:,guard]<=limit+1e-6,axis=2)&(up_groups[:,None]!=down_groups)
    if not feasible.any():
        return None
    gains=np.array([m[1] for m in ups])[:,None]+np.array([m[1] for m in downs])[None,:]
    ranking=np.where(feasible,gains,-np.inf)
    a,b=np.unravel_index(ranking.argmax(),ranking.shape)
    if ranking[a,b]<=1e-7:
        return None
    return ups[a][0]+downs[b][0],ranking[a,b],up_spend[a]+down_spend[b]

def refine(guard):
    plan=starting.copy()
    total_spend=baseline_subsidy.copy()
    limiting=guard[int(np.argmax(total_spend[guard]))]
    cache=[group_moves(plan,i,True,limiting) for i in range(len(order))]
    repaired=0
    while (total_spend[guard]>limit+1e-6).any():
        all_moves=[move for group in cache for move in group[0]]
        gains=np.asarray([m[1] for m in all_moves])
        spends=np.asarray([m[2] for m in all_moves])[:,guard]+total_spend[guard]
        saved=np.maximum(total_spend[guard]-limit,0).sum()-np.maximum(spends-limit,0).sum(axis=1)
        acceptable=saved>1e-6
        assert acceptable.any(), "No progress in budget repair"
        ranked=np.full(len(saved),np.inf)
        ranked[acceptable]=-gains[acceptable]/saved[acceptable]
        ops,_,change=all_moves[ranked.argmin()]
        total_spend+=change
        group,i,t,k=ops[0]
        plan[order[group][i],t]=k
        cache[group]=group_moves(plan,group,True,limiting)
        repaired+=1
    n_single=n_pair=edits=0
    while edits<48:
        best=best_feasible([m for group in cache for m in group[0]],total_spend,guard)
        if edits<=46:
            paired=best_feasible([m for group in cache for m in group[3]],total_spend,guard)
            cross=best_cross_group([m for group in cache for m in group[1]],
                                   [m for group in cache for m in group[2]],total_spend,guard)
            candidates=[x for x in (best,paired,cross) if x is not None]
            best=max(candidates,key=lambda p:p[1]) if candidates else None
        if best is None:
            break
        ops,_,change=best
        total_spend+=change
        changed=set()
        for group,i,t,k in ops:
            plan[order[group][i],t]=k
            changed.add(group)
        for group in sorted(changed):
            cache[group]=group_moves(plan,group,True,limiting)
        edits+=len(ops)
        n_single+=(len(ops)==1)
        n_pair+=(len(ops)==2)
    gm,sp=metrics(plan)
    np.testing.assert_allclose(sp,total_spend,atol=1e-5)
    assert (sp[guard]<=limit+1e-4).all()
    assert legal[np.arange(model.n)[:,None],plan].all()
    return plan,repaired,n_single,n_pair,gm,sp

print(batch,"reference","GMV",np.round(baseline_gmv,2),"subsidy",np.round(baseline_subsidy,2),flush=True)
for name, guard in (("elastic10",list(range(5))),("elastic20",list(range(6)))):
    plan,repaired,singles,pairs,gm,sp=refine(guard)
    print(batch,name,"budget repairs",repaired,"single moves",singles,"paired moves",pairs,"edited rows",np.count_nonzero(plan!=starting),
          "GMV",np.round(gm,2),"subsidy",np.round(sp,2),flush=True)
    with (Path("artifacts")/f"{batch}-verification-{name}.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.writer(out)
        writer.writerow(("sku_id","date","discount"))
        writer.writerows((sid,day,f"{tier[plan[i,t]]:.1f}") for i,sid in enumerate(model.sku_id) for t,day in enumerate(dates))

