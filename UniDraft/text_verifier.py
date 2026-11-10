"""Greedy causal verification, independent candidate caches and request RNG."""
from contextlib import contextmanager
from copy import deepcopy
import random
from types import SimpleNamespace
import numpy as np
import torch
from transformers.cache_utils import DynamicCache

def _native_greedy(target, embeddings, count, eos):
    config = deepcopy(target.llm.generation_config)
    config.eos_token_id = [] if eos is None else eos
    config.forced_eos_token_id = None
    return target.llm.generate(inputs_embeds=embeddings, generation_config=config,
        do_sample=False, use_cache=True, max_new_tokens=count,
        eos_token_id=config.eos_token_id, pad_token_id=getattr(target.tokenizer, 'pad_token_id', 0),
        temperature=None, top_p=None, top_k=None, repetition_penalty=1.)


@contextmanager
def request_seed(seed, device):
    """Isolate Python/NumPy (MAR orders)/Torch RNG for one request."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _verify_target(target,cache,pending,draft,propose):
    candidates=getattr(propose,'last_candidates',None)
    if candidates is None or candidates.shape[0]==1:
        output=target.llm_model(input_ids=torch.cat((pending,draft),1),past_key_values=cache,
                                use_cache=True,return_dict=True)
        return output,draft
    # Each candidate has its own causal continuation. Reuse HF cache batching
    # rather than inventing a tree attention mask or mixing candidate states.
    width=candidates.shape[0]
    cache.batch_repeat_interleave(width)
    output=target.llm_model(input_ids=torch.cat((pending.expand(width,-1),candidates),1),
                            past_key_values=cache,use_cache=True,return_dict=True)
    logits=target.llm.get_output_embeddings()(output.last_hidden_state)
    predicted=logits.argmax(-1)
    lengths=(predicted[:,:draft.shape[1]]==candidates).long().cumprod(-1).sum(-1)
    chosen=int(lengths.argmax())
    cache.batch_select_indices(torch.tensor([chosen],device=pending.device))
    propose.features.select_batch(chosen)
    return SimpleNamespace(last_hidden_state=output.last_hidden_state[chosen:chosen+1],
                           v8_verified_logits=logits[chosen:chosen+1]),candidates[chosen:chosen+1]


def _verification_logits(head,output):
    logits=getattr(output,'v8_verified_logits',None)
    return head(output.last_hidden_state) if logits is None else logits


@torch.no_grad()
def specialized_speculative_greedy(target, embeddings, propose, *, max_new_tokens=128, block_size=4, eos_token_id=None):
    """Greedy prefix verification with pending-token KV rollback."""
    if embeddings.shape[0] != 1 or embeddings.shape[1] < 1:
        raise ValueError('V7 currently supports one unpadded, nonempty request')
    if max_new_tokens < 0 or block_size < 1:
        raise ValueError('Invalid output length or block size')
    if target.training:
        raise ValueError('Verifier must be in eval mode')
    stats = dict(target_prefills=0, verification_calls=0, proposed=0, accepted=0)
    if max_new_tokens == 0:
        return (torch.empty((1, 0), dtype=torch.long, device=embeddings.device), stats)
    head = target.llm.get_output_embeddings()
    output = target.llm_model(inputs_embeds=embeddings, past_key_values=DynamicCache(), use_cache=True, return_dict=True)
    cache = output.past_key_values
    result = head(output.last_hidden_state[:, -1:]).argmax(-1)
    stats['target_prefills'] += 1
    while result.shape[1] < max_new_tokens:
        if eos_token_id is not None and int(result[0, -1]) == eos_token_id:
            break
        count = min(block_size, max_new_tokens - result.shape[1])
        if hasattr(propose, 'proposal_count'):
            count = propose.proposal_count(result, count)
        draft = propose(result, count)
        if draft.shape != (1, count) or draft.dtype != torch.long or draft.device != result.device:
            raise ValueError('Proposal must contain exactly count IDs on the verifier device')
        start = cache.get_seq_length()
        (output, draft) = _verify_target(target, cache, result[:, -1:], draft, propose)
        logits = _verification_logits(head, output)
        predictions = logits.argmax(-1)
        accepted = int((predictions[:, :count] == draft).long().cumprod(1).sum())
        stats['verification_calls'] += 1
        stats['proposed'] += count
        chunk = torch.cat((draft[:, :accepted], predictions[:, accepted:accepted + 1]), 1)
        chunk = chunk[:, :max_new_tokens - result.shape[1]]
        if eos_token_id is not None:
            eos = (chunk[0] == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos):
                chunk = chunk[:, :int(eos[0]) + 1]
        stats['accepted'] += min(accepted, chunk.shape[1])
        result = torch.cat((result, chunk), 1)
        cache.crop(start + 1 + min(accepted, chunk.shape[1]))
        if eos_token_id is not None and int(result[0, -1]) == eos_token_id:
            break
    return (result, stats)
