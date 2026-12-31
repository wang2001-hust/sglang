"""Batched prefill test on a real two-group SGLang Engine with live PP sends.

The scheduler owns request placement, cache allocations and logprob responses.
Attention groups alternate as dense pipeline stages. FFN, cache and logit
ownership stay with the original request group. This is a diagnostic adapter
for fixed 8x64 prefill only. Physical HCCL is TP4/DP2/PP1/EP8.
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from chain_common import (BATCH, LENGTH, S, LOCAL_ROWS, GROUP_ROWS, FULL_BATCH,
                          tensors, annotate, hop, waves)
from contract import (TP, H, V, LAYERS, WORLD, labels, read, write, array_hash)


def generate(engine,args,marker,root):
    for wave, rows in waves(args.cases,args.chain=="pilot"):
        print("CHAIN_REQ",wave,list(rows),flush=True)
        write(marker,dict(name="__chain__",wave=wave,pair=rows))
        output = engine.generate(input_ids=[c["tokens"] for c in rows.values()],
                     sampling_params=dict(temperature=0.0,max_new_tokens=1,ignore_eos=True),
                     return_logprob=True,logprob_start_len=0)
        deadline = time.monotonic()+180
        while not all((root/f"rank{r}"/f"{wave}.json").is_file() for r in range(WORLD)):
            if time.monotonic()>deadline:
                raise TimeoutError("missing final batch rank")
            time.sleep(.05)
        marker.unlink()
        if not isinstance(output,list) or len(output)!=FULL_BATCH:
            raise ValueError("missing responses")
        for (key,case),response in zip(rows.items(),output):
            inputs = [x[1] for x in response["meta_info"]["input_token_logprobs"]]
            if inputs!=case["tokens"] or len(response["output_ids"])!=1:
                raise ValueError("response order")
            write(root/f"{wave}_{key}.response.json",response)
        print("CHAIN_OK",wave,flush=True)


def begin(cap,args,request):
    tokens, pos, batch = args[:3]
    rows = request["pair"]
    wave = request["wave"]
    shape = (int(batch.batch_size),int(tokens.numel()),int(pos.numel()))
    if (not batch.forward_mode.is_extend() or batch.forward_mode.is_idle()
            or shape!=(BATCH,GROUP_ROWS,GROUP_ROWS)
            or batch.seq_lens.tolist()!=[LENGTH]*BATCH
            or pos.tolist()!=list(range(LENGTH))*BATCH):
        raise ValueError(("expected full 8 x 64 prefill",cap.rank,wave,shape,batch.seq_lens.tolist()))
    lookup = {tuple(c["tokens"]):k for k,c in rows.items()}
    names = [lookup[tuple(row)] for row in tokens.reshape(BATCH,LENGTH).tolist()]
    cap.batch, cap.wave = names, wave
    if cap.expected["lane"]==0:
        release = cap.releases[-1]
        if (release["pair"]!=list(rows) or release["count"]!=BATCH
                or release["index"]!=int(wave[1:])):
            raise ValueError(("scheduler did not release the full batch",release))
        cap.release = release
    cap.data.update(tensors(rows,names))
    cap.chain_now = cap.active = True
    cap.reserved_rows = GROUP_ROWS
    cap.hops,cap.cache_hops,cap.cache,cap.gates = {},{},{},{}
    cap.t0 = time.monotonic()
    print("CHAIN_ENTER",cap.rank,cap.wave,names,flush=True)


def swap(cap,tag,x,cache=False):
    peer = cap.rank^TP
    x = x.contiguous()
    y = torch.empty_like(x)
    if cap.rank<TP:
        dist.isend(x,dst=peer).wait()
        dist.irecv(y,src=peer).wait()
    else:
        dist.irecv(y,src=peer).wait()
        dist.isend(x,dst=peer).wait()
    hop(cap.cache_hops if cache else cap.hops,tag,x,y)
    return y


def cache_slots(batch):
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool
    buf = get_req_to_token_pool().req_to_token
    rows = batch.req_pool_indices.tolist()
    if len(set(rows))!=BATCH:
        raise ValueError("non-unique request IDs")
    table = [buf[idx,:LENGTH].tolist() for idx in rows]
    if (batch.out_cache_loc.reshape(BATCH,LENGTH).tolist()!=table
            or len({v for row in table for v in row})!=GROUP_ROWS):
        raise ValueError("invalid scheduler slot map")
    return table


def attention(attn,x,pos,batch,tp,hcom,cap):
    from sglang.srt.layers.telechat_single import _ag, _agmm, _mmrs, _constants, _rotate, _read_cache
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    i,heads = attn.layer_id,attn.num_local_heads
    if heads!=32 or attn.o_proj.reduce_results or x.size(0)!=LOCAL_ROWS:
        raise ValueError("attention TP4 expected")
    qkv = attn.fused_qkv_a_proj_with_mqa(x)[0]
    qa,kva,pe = qkv.split((1536,512,64),-1)
    qn = attn.q_a_layernorm(qa.contiguous())
    kn = attn.kv_a_layernorm(kva.contiguous())
    q_up = _agmm(qn,attn.q_b_proj,tp,hcom)
    kv_up = _agmm(kn,attn.kv_b_proj,tp,hcom)
    cap.project[i] = dict(mc2=True, input_rows=LOCAL_ROWS, rs_extent=GROUP_ROWS,
                          q_shape=list(q_up.shape),kv_shape=list(kv_up.shape),
                          ag="npu_all_gather_base_mm",rs="npu_mm_reduce_scatter_base")
    if i in (0,4):
        for k,t in (("qkv",qkv),("q_norm",qn),("kv_norm",kn),("q_up",q_up),("kv_up",kv_up)):
            cap.save(f"mla_{k}_{i}",t)
    inv, mask = _constants(q_up.device,64,float(attn.rope_theta))
    phase = pos.reshape(-1,1).float()*inv
    angle = torch.cat((phase,phase),dim=-1).unsqueeze(1)
    cos, sin = angle.cos(), angle.sin()
    nope, rotary = q_up.reshape(GROUP_ROWS,heads,192).split((128,64),-1)
    query = torch.cat((nope,_rotate(rotary,cos,sin)),-1)
    kpe = _rotate(_ag(pe.contiguous(),tp)[:,None],cos,sin)
    key = _ag(kn,tp)[:,None]
    # The scheduler assigns pages to the original physical group. On odd
    # stages, return the new latent KV to its owner. Read the mapped cache
    # before the attention call and return those actual values to the stage.
    pair = torch.cat((key,kpe),-1)
    actual = swap(cap,f"write_{i}",pair,True) if i%2 else pair
    k,pe = [v.contiguous() for v in actual.split((512,64),-1)]
    pool = get_token_to_kv_pool()
    locations = batch.out_cache_loc.reshape(BATCH,LENGTH).t().contiguous().reshape(-1)
    pool.set_kv_buffer(attn,locations,k,pe)
    slots = np.asarray(cap.slots).T.reshape(-1).tolist()
    old,rot = _read_cache(pool,i,slots)
    observed = torch.cat((old,rot),dim=-1).reshape(GROUP_ROWS,1,576)
    if not torch.equal(observed,actual):
        raise ValueError(("cache storage",i))
    back = swap(cap,f"read_{i}",observed,True) if i%2 else observed
    if not torch.equal(back,pair):
        raise ValueError(("cache after handoff",i))
    cap.cache[i] = dict(rows=GROUP_ROWS,sha256=array_hash(observed.float().cpu().numpy()))
    key_nope, value = kv_up.reshape(GROUP_ROWS,heads,256).split((128,128),-1)
    k = torch.cat((key_nope,back[:,:,512:].expand(-1,heads,-1)),-1)
    def bnsd(t):
        return t.reshape(LENGTH,BATCH,heads,-1).permute(1,2,0,3).contiguous()
    y = torch_npu.npu_fusion_attention(bnsd(query),bnsd(k),bnsd(value),heads,"BNSD",
            atten_mask=mask,scale=1.0/math.sqrt(192),keep_prob=1.0,
            pre_tockens=2147483647,next_tockens=0,inner_precise=0,sparse_mode=2)[0]
    context = y.permute(2,0,1,3).contiguous().reshape(GROUP_ROWS,-1)
    if i in (0,4):
        cap.save(f"mla_context_{i}",context)
    return _mmrs(context,attn.o_proj,tp,hcom)


def forward(model,input_ids,positions,batch):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.telechat_single import _ag, _slice, feed_forward
    cap = model.x4_record
    p = get_parallel()
    if (p.attn_tp_size,p.attn_dp_size,p.moe_ep_size,p.pp_group.world_size)!=(4,2,8,1):
        raise ValueError("unexpected physical rank groups")
    tp,ep,lane = p.attn_tp_group.device_group,p.moe_ep_group.device_group,p.attn_tp_rank
    cap.slots = cache_slots(batch)
    hcom = tp._get_backend(torch.device("npu")).get_hccl_comm_name(p.attn_tp_group.rank)
    ids = input_ids.reshape(BATCH,LENGTH).t().contiguous().reshape(-1)
    pos = positions.reshape(BATCH,LENGTH).t().contiguous().reshape(-1)
    local_ids = _slice(ids,lane,LOCAL_ROWS)
    emb = _slice(model.embed_input_ids(ids),lane,LOCAL_ROWS)
    cap.save("embed",emb)
    x = emb[:,None,:].expand(LOCAL_ROWS,4,H).contiguous().reshape(LOCAL_ROWS,4*H)
    for i in range(LAYERS):
        layer = model.layers[i]
        a,b = layer.attn_hc,layer.ffn_hc
        a.tp8_reference = b.tp8_reference = True
        pre,res,post,_ = a.hc_pre(x,None,None)
        norm = layer.input_layernorm(pre)
        cap.save(f"attn_norm_{i}",norm)
        y = attention(layer.self_attn,norm,pos,batch,tp,hcom,cap)
        cap.save(f"attn_{i}",y)
        x = a.hc_post(y,x,res,post)
        cap.save(f"post_attn_{i}",x)
        pre,res,post,_ = b.hc_pre(x,None,None)
        norm = layer.post_attention_layernorm(pre)
        cap.save(f"ffn_norm_{i}",norm)
        local = swap(cap,f"to_ffn_{i}",norm) if i%2 else norm
        y = feed_forward(layer.mlp,local,local_ids,ep,lane,cap,i,GROUP_ROWS)
        cap.save(f"ffn_{i}",y)
        if i%2:
            y = swap(cap,f"from_ffn_{i}",y)
        x = b.hc_post(y,x,res,post)
        cap.save(f"layer_{i}",x)
        if x.dtype!=torch.float32 or tuple(x.shape)!=(LOCAL_ROWS,4*H):
            raise ValueError("bad stage output")
        x = swap(cap,f"pp_{i}" if i+1<LAYERS else "to_head",x)
    norm = model.norm(model.hc_head(x.reshape(LOCAL_ROWS,4,H)))
    cap.save("norm",norm)
    return _ag(norm,tp).reshape(LENGTH,BATCH,H).transpose(0,1).contiguous().reshape(GROUP_ROWS,H)


def finish(cap,output):
    gathered = torch.cat(cap.projected,0)
    local = torch.cat(cap.local_parts,0)
    if tuple(gathered.shape)!=(GROUP_ROWS,V) or tuple(local.shape)!=(GROUP_ROWS,V//TP):
        raise ValueError(("head shape",gathered.shape,local.shape))
    full = gathered.view(BATCH,LENGTH,V)
    if not torch.equal(output.next_token_logits.float(),full[:,-1]):
        raise ValueError("sampled logits are not the final positions")
    lp = gathered.log_softmax(-1).reshape(BATCH,LENGTH,V)
    greedy = lp.max(dim=-1).values
    ids = torch.tensor(cap.data["labels"],dtype=torch.long,device=lp.device)
    selected = lp[:,:-1].gather(2,ids.unsqueeze(-1)).squeeze(-1)
    cap.data.update(local_logits=local.cpu().numpy().copy(),
                    target_logprob=selected.cpu().numpy().copy(),
                    greedy_logprob=greedy.cpu().numpy().copy())
    values = full.cpu().numpy()
    if not np.isfinite(values).all() or not all(np.isfinite(x).all() for x in cap.data.values()):
        raise FloatingPointError("nonfinite batched result")
    if set(cap.comm)!=set(range(LAYERS)) or set(cap.project)!=set(cap.comm):
        raise ValueError("missing projection or EP8")
    meta = annotate(dict(wave=cap.wave,batch=cap.batch,rank=cap.rank,slots=cap.slots,comm=cap.comm,
                   hops=cap.hops,cache=cap.cache,cache_hops=cap.cache_hops,project=cap.project,
                   request_linear=cap.gates,
                   logits=array_hash(values),local_logits=array_hash(cap.data["local_logits"]),
                   logprob=array_hash(cap.data["target_logprob"]),
                   elapsed_s=time.monotonic()-cap.t0),cap.rank)
    if cap.rank%TP==0:
        meta["batch_release"] = cap.release
    np.savez(cap.path/(cap.wave+".npz"),**cap.data)
    write(cap.path/(cap.wave+".json"),meta)
    cap.active = cap.chain_now = False
    print("CHAIN_DONE",cap.wave,cap.rank,flush=True)
