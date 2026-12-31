"""One rank's SGLang model, native communication, logits and vendor observations."""
from __future__ import annotations

import inspect
import json
import os
import socket
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from x4_layout import (
    E, ENVELOPE, EP, K, TP, V, array_hash, digest, load_cases, members,
    physical_groups, read, require, trajectory, write,
)
from x4_sg_contract import ENV, boundary_claim, publish, resume, wait
from x4_sg_load import absolute_name, device_samples, install_loader


class RankCapture:
    tp = TP
    dual = pipeline_only = chain_now = request_linear = False
    mc2 = tile_six = reserve = k_major = slot_proof = align_gate = align_shared = True
    reserved_rows = ENVELOPE

    def __init__(self, config):
        self.config = cfg = config
        self.root = Path(cfg["root"])
        self.offset, self.shift = cfg["stage_offset"], cfg["shift"]
        self.cases = list(load_cases(self.root/"trajectory.json").items())
        require(digest((self.root/"trajectory.json").read_bytes()) == cfg["input_sha256"], "input changed")
        self.pilot = cfg["pilot"]
        self.index = self.cursor = 0
        self.active = self.identified = False

    def attach(self, parent, name, child):
        if type(parent).__name__ != "TeleChatV4ForCausalLM" or name != "logits_processor":
            return
        import cmhc_hooks as mhc
        from x4_sg_forward import forward_model
        require(not hasattr(self, "lm") and mhc.FUSED, "expected exactly one vendor target")
        model = parent.model
        cfg = model.config
        require(not cfg.telechat_tp8_reference and cfg.use_fused_mhc and
                not cfg.use_fused_mhc_head and not cfg.use_fused_situ_glu, "bad model switches")
        self.lm, self.processor, self.mhc = parent, child, mhc
        c = self.config
        self.info = self.expected = info = members(
            dist.get_rank(), c["pp"], self.offset, c["metadata"]["reduced"], c["logical_pp"])
        self.rank = info["rank"]
        self.terminal = info["stage"] == info["pp"] - 1
        self.mtp = self.terminal and c["mtp"]
        self.trunk = []
        self.path = self.root / f"rank{self.rank}"
        self.path.mkdir(mode=0o700, exist_ok=False)
        if info["segmented"] and not self.terminal and model.pp_group.is_last_rank:
            (self.path/"handoff").mkdir(mode=0o700)
        require((model.start_layer+self.shift, model.end_layer+self.shift)
                == (info["layers"][0], info["layers"][-1]+1), "worker PP interval")
        require(cfg.num_hidden_layers == sum(c["physical_partition"])
                and cfg.n_routed_experts == E and cfg.num_experts_per_tok == K
                and cfg.num_hash_layers == max(0, 3-self.shift)
                and cfg.cmhc_gamma_num_layers == c["gamma_layers"]-self.shift
                and cfg.cmhc_gamma == c["gamma"], "wrong layer-dependent config")
        self.check_groups()
        if self.mtp:
            from x4_sg_mtp import construct_draft
            construct_draft(self)
        install_loader(self)
        from x4_sg_vendor import activate
        from check_vendor import mapped_vendor
        self.sg_plugins = activate()
        mhc.prepare_sg(self)
        self.sg_maps = mapped_vendor()
        # This synchronous probe runs one request at a time. Bound idle
        # host-control polling without skipping messages or changing PP order.
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
        native_ingest = SchedulerPPMixin._pp_ingest_requests
        def ingest(scheduler):
            received = native_ingest(scheduler)
            if not received and not any(mb is not None for mb in scheduler.mbs):
                time.sleep(.005)
            return received
        SchedulerPPMixin._pp_ingest_requests = ingest
        model.x4_record = self
        model.forward = types.MethodType(forward_model, model)
        model.register_forward_pre_hook(self.begin)
        (child if self.terminal else model).register_forward_hook(self.finish)
        if self.terminal:
            # Tap the actual local LM head before gathering, then the full
            # projection before the sampler. Never project a second copy.
            local_head, get_logits = child._compute_lm_head, child._get_logits

            def project_local(*args, **kwargs):
                out = local_head(*args, **kwargs)
                if self.active and not self.pilot:
                    require(torch.is_tensor(out) and out.size(-1) == V//TP, "TP vocabulary shard")
                    self.local_parts.append(out.detach().float().clone())
                return out

            def project(*args, **kwargs):
                out = get_logits(*args, **kwargs)
                if self.active and not self.pilot:
                    require(torch.is_tensor(out) and out.size(-1) == V, "full vocabulary projection")
                    self.projected.append(out.detach().float().clone())
                return out

            child._compute_lm_head = project_local
            child._get_logits = project

    def check_groups(self):
        from sglang.srt.runtime_context import get_parallel
        p, info = get_parallel(), self.info
        groups = dict(tp=list(p.tp_group.ranks), ep=list(p.moe_ep_group.ranks),
                      pp=list(p.pp_group.ranks))
        require(groups == physical_groups(info), ("physical mesh", self.rank, groups))
        require(dist.get_world_size() == info["physical_world"]
                and p.pp_group.world_size == info["physical_pp"]
                and p.pp_group.rank_in_group == info["physical_stage"]
                and p.tp_rank == p.moe_ep_rank == p.attn_tp_rank == info["lane"]
                and p.tp_size == p.attn_tp_size == TP and p.moe_ep_size == EP
                and p.moe_dp_size == p.moe_tp_size == p.attn_cp_size == p.attn_dp_size == 1,
                ("unexpected groups", self.rank))
        local_count = info["physical_world"] // self.config["nnodes"]
        require(info["physical_rank"] // local_count == self.config["node_rank"] and
                torch.npu.current_device() == info["physical_rank"] % local_count, "worker placement")
        actual = {}
        for axis, group in (("tp", p.tp_group), ("ep", p.moe_ep_group), ("pp", p.pp_group)):
            local = dist.get_rank(group=group.device_group)
            require(groups[axis][local] == info["physical_rank"], ("group rank", axis, local))
            actual[axis] = dict(ranks=groups[axis], local=local,
                                name=str(getattr(group.device_group, "group_name", axis)))
        return actual

    def topology(self):
        from x4_sg_attention import attention
        from sglang.srt.layers import telechat_single
        from sglang.srt.layers import telechat_tp8_attention, telechat_tp8_moe
        from sglang.srt.managers import scheduler_pp_mixin
        model, info = self.lm.model, self.info
        groups = self.check_groups()
        samples = device_samples(model, info, self.shift)
        executed = list(info["layers"])
        if self.mtp:
            i = self.config["metadata"]["layers"]
            executed.append(i)
            samples.update(device_samples(self.draft_view, dict(info, layers=[i]), 0))
        require(samples == self.source_samples, ("expert readback mismatch", self.rank))
        del self.source_samples
        fast = bool(self.processor.input_logprob_processor.enable_fast_input_logprobs)
        require(self.lm._telechat_loaded and not fast, "missing weights or fast input scoring")
        params = {
            absolute_name(k, self.shift): [list(v.shape), str(v.dtype)]
            for k, v in self.lm.named_parameters()
        }
        hc = {}
        for key, fp in self.mhc.params_sg(model).items():
            role, index = key.rsplit("_", 1)
            hc[f"{role}_{int(index)+self.shift}"] = fp
        if self.mtp:
            hc.update(self.mhc.params_sg(self.draft_view))
            params.update({f"mtp.{k}": [list(v.shape), str(v.dtype)]
                           for k, v in self.draft.named_parameters()})
        modules = [type(self.lm), model.forward, self.mhc, telechat_single, attention,
                   telechat_tp8_attention, telechat_tp8_moe, scheduler_pp_mixin,
                   type(self.processor), type(self), install_loader]
        files = {Path(inspect.getfile(m)).resolve() for m in modules}
        meta = self.config["metadata"]
        result = dict(**info, groups=groups, executed_layers=executed, mtp=self.mtp,
                      cmhc_plugins=self.sg_plugins, cmhc_maps=self.sg_maps,
                      mtp_requested=self.config["mtp"], nextn=self.draft_info if self.mtp else None,
                      mtp_inventory=meta["mtp"], mc2=True, tile_six=True, slot_proof=True,
                      k_major=True, envelope=ENVELOPE, expert_samples=samples, shapes=params,
                      pid=os.getpid(), hostname=socket.gethostname(), device=torch.npu.current_device(),
                      node_rank=self.config["node_rank"], visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                      torch=torch.__version__, model=type(self.lm).__name__,
                      metadata=meta, manifest=meta["manifest"], config=meta["config"],
                      loaded=True, num_tensors=self.num_tensors, fast_input_logprobs=fast,
                      source_table_sha256=digest((self.path/"source_digests.json").read_bytes()),
                      side="SG", job=self.config["job"], input_sha256=self.config["input_sha256"],
                      physical_partition=self.config["physical_partition"],
                      kv_layer_shift=self.shift, code={str(f): digest(f.read_bytes()) for f in files},
                      mhc=dict(**self.mhc_info, parameters=hc, layers=executed),
                      memory_after_load=list(torch.npu.mem_get_info()))
        write(self.path/"topology.json", result)
        self.identified = True

    def begin(self, model, args):
        self.active = False
        self.comm, self.project, self.slots = {}, {}, []
        self.data, self.projected, self.local_parts = {}, [], []
        self.boundary = {}
        issue = self.root / f"issued_{self.offset}_{self.index}.json"
        ready = self.root / f"ready_{self.offset}_{self.config['node_rank']}.json"
        if not issue.is_file():
            if not ready.is_file() and not self.identified:
                # Engine setup may execute an internal eager warmup. It is
                # never accepted as a request or as evidence of a real score.
                return
            wait(self.root, [issue], min(self.config["deadline"], time.monotonic()+120), self.offset)
        if not self.identified:
            self.topology()
        self.key, case = self.cases[self.index]
        require(read(issue) == {"job": self.config["job"], "name": self.key}, "unissued request")
        ids, positions, batch = args[:3]
        self.scheduled = int(positions.numel())
        rows = int(getattr(batch, "_original_num_tokens", None) or self.scheduled)
        require(0 < rows <= self.scheduled and self.scheduled-rows < TP and
                int(getattr(batch, "_original_batch_size", None) or batch.batch_size) == 1,
                ("unexpected schedule", rows, self.scheduled))
        idx = positions[:rows].cpu().numpy().reshape(-1)
        start, stop = self.cursor, self.cursor+rows
        self.seq = trajectory(case)
        require(stop <= len(self.seq) and idx.tolist() == list(range(start, stop)),
                ("noncausal positions", self.rank, idx, start))
        self.mode = "decode" if batch.forward_mode.is_decode() else "prefill"
        self.natural = self.pilot or self.key.startswith("NAT_")
        self.engine_token = None
        if self.mode == "decode":
            require(rows == 1 and start >= len(case["tokens"])
                    and getattr(batch, "input_ids_global", None) is None, "unexpected decode")
            self.engine_token = int(ids.reshape(-1)[0].item())
            if not self.natural:
                # Teacher force only the current token, after the scheduler
                # chose its genuine cached decode step. No logits are inputs.
                ids = ids.clone()
                ids.reshape(-1)[0] = int(self.seq[start])
        else:
            require(batch.forward_mode.is_extend() and stop <= len(case["tokens"]), "prefill range")
        actual = ids.reshape(-1)[:rows].tolist()
        if not (self.pilot and self.mode == "decode"):
            require(actual == self.seq[start:stop].tolist(), ("wrong SG prefix", self.key, start))
        self.active = True
        self.start, self.stop = start, stop
        self.base = self.path / f"{self.key}.{start:04d}"
        require(not Path(str(self.base)+".json").exists(), "duplicate engine step")
        self.data.update(positions=idx.astype(np.int32), tokens=np.array(actual, dtype=np.int32))
        self.before = self.mhc.start()
        self.t0 = time.monotonic()
        return (ids, *args[1:])

    def save(self, key, value, integer=False):
        if not self.active or self.pilot:
            return
        if self.shift and key.startswith("mla_"):
            field, index = key.rsplit("_", 1)
            key = f"{field}_{int(index)+self.shift}"
        require(key not in self.data, ("duplicate observed tensor", key))
        x = value.detach().to(device="cpu", dtype=torch.int32 if integer else torch.float32, copy=True)
        a = x.reshape(value.shape[0], -1).numpy()
        require(np.isfinite(a).all(), ("nonfinite boundary", key, self.rank))
        self.data[key] = a

    def handoff(self, producer, size):
        path = self.root/f"rank{producer}"/"handoff"/f"{self.key}.{self.start:04d}.npy"
        claim = boundary_claim(self.config["job"], self.key, producer, self.start,
                               self.stop, self.mode, self.seq, size)
        return path, claim

    def publish_residual(self, x):
        require(x.dtype == torch.bfloat16, "BF16 residual required")
        path, claim = self.handoff(self.rank, x.shape[0])
        words = x.detach().cpu().contiguous().view(torch.int16).numpy().view("<u2")
        self.boundary["out"] = publish(path, claim, words)

    def resume_residual(self, size, device):
        path, claim = self.handoff(self.rank-TP, size)
        self.boundary["in"], words = resume(path, claim)
        return torch.from_numpy(words.view("<i2")).view(torch.bfloat16).to(device)

    def score(self, output, details):
        rows = self.stop-self.start
        logits = torch.cat(self.projected, 0)
        if logits.shape[0] == self.scheduled and rows != self.scheduled:
            logits = logits[:rows]
        require(logits.shape == (rows, V) and bool(torch.isfinite(logits).all()),
                ("invalid full projection", logits.shape, rows))
        last = output.next_token_logits.detach().float()
        last = last[:1] if self.mode == "decode" else last[-1:]
        require(torch.equal(logits[-1:], last), "mismatched next-token projection")
        scores = logits.log_softmax(-1)
        require(bool(torch.isfinite(scores).all()), "nonfinite log probabilities")
        self.data["greedy_logprob"] = scores.max(dim=-1).values.cpu().numpy().copy()
        successor = self.seq[self.start+1:self.stop+1]
        if len(successor):
            targets = torch.tensor(successor, dtype=torch.long, device=logits.device)
            selected = scores[:len(targets)].gather(1, targets[:, None])
            self.data["target_logprob"] = selected.cpu().numpy().reshape(-1).copy()
        else:
            self.data["target_logprob"] = np.empty(0, dtype=np.float32)
        full = logits.cpu().numpy()
        lo = self.info["lane"]*(V//TP)
        part = torch.cat(self.local_parts, 0)[:rows].cpu().numpy().copy()
        expected = full[:, lo:lo+V//TP]
        require(part.shape == expected.shape and array_hash(part) == array_hash(expected),
                "actual TP shard and gathered logits differ")
        self.data["local_logits"] = part
        details.update(logits=array_hash(full), logprob=array_hash(self.data["target_logprob"]),
                       local_logits=array_hash(part), raw_lm_head=True,
                       greedy_logprob=array_hash(self.data["greedy_logprob"]))
        if self.info["lane"] == 0:
            self.data["logits"] = full

    def finish(self, lm, args, output):
        if not self.active:
            return
        require(len(self.slots) == self.stop and self.slots[:self.start] == getattr(self, "prev", []),
                ("KV history changed", self.key, self.start))
        self.prev = self.slots
        rows = self.stop - self.start
        calls = self.mhc.finish(self.before, self.info["layers"])
        require(calls["vendor_mapped"] and calls["mode"] == "vendor", "unmapped CMHC")
        require(set(self.comm) == set(self.project) == set(self.info["layers"]), "missing EP or MC2 step")
        details = dict(start=self.start, stop=self.stop, mode=self.mode, comm=self.comm,
                       slots=self.slots, project=self.project, natural=self.natural,
                       engine_token=self.engine_token, scheduled=self.scheduled,
                       sp_padding=(-rows)%TP, reserved_rows=ENVELOPE, data_lane=None,
                       mhc=calls, handoff=self.boundary, job=self.config["job"],
                       rank=self.rank, pilot=self.pilot, scheduler_only_head=(
                           self.info["physical_stage"] == self.info["physical_pp"]-1 and not self.terminal))
        if not self.pilot:
            first = self.info["layers"][0]
            require(all(f"mla_{tag}_{first}" in self.data
                        for tag in ("qkv", "q_norm", "kv_norm", "q_up", "kv_up", "context")),
                    ("incomplete MLA probe", self.rank, first))
            for edge in ("pp_in", "pp_out"):
                if edge in self.data:
                    details[edge] = array_hash(self.data[edge])
            details["pp_hash"] = details["pp_in" if self.terminal else "pp_out"]
            for i in self.info["layers"]:
                require(all(f"{tag}_{i}" in self.data for tag in (
                    "ids", "scores", "gmm_in", "gmm_out", "order", "attn_hin", "ffn_hin", "layer")),
                    ("lost stage evidence", self.rank, i))
            if self.terminal:
                self.score(output, details)
                if self.mtp and self.stop == len(self.seq):
                    from x4_sg_mtp import run_draft
                    run_draft(self, self.cases[self.index][1])
                    self.trunk = []
            with open(str(self.base)+".npz", "xb") as stream:
                np.savez(stream, **self.data)
        else:
            details["pilot_ids"] = self.data["tokens"].tolist()
            if self.terminal and self.stop >= len(self.cases[self.index][1]["tokens"]):
                # A pilot saves only the selected ID. Include the extra final
                # sample, which has no following model input to check it against.
                row = output.next_token_logits[0 if self.mode == "decode" else -1].detach()
                vocab = row.float().cpu().numpy()
                require(vocab.shape == (V,) and np.isfinite(vocab).all(), "invalid pilot vocabulary")
                details["pilot_greedy_id"] = int(vocab.argmax())
        details.update(elapsed_s=time.monotonic()-self.t0, peak_allocated=torch.npu.max_memory_allocated())
        write(str(self.base)+".json", details)
        self.active = False
        self.cursor = self.stop
        if self.stop == len(self.seq):
            self.index += 1
            self.cursor = 0
            self.prev = []
        self.data, self.local_parts, self.projected = {}, [], []


def install():
    cap = RankCapture(json.loads(os.environ[ENV]))
    return torch.nn.modules.module.register_module_module_registration_hook(cap.attach)
