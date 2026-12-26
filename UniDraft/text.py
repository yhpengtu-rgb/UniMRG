"""DFlash proposals with causal target verification."""

import heapq
from copy import deepcopy

import numpy as np
import torch
from transformers import DynamicCache

from .model import TargetFeatures


def _native_greedy(target, embeddings, count, eos):
    config = deepcopy(target.llm.generation_config)
    config.eos_token_id = [] if eos is None else eos
    config.forced_eos_token_id = None
    return target.llm.generate(
        inputs_embeds=embeddings,
        generation_config=config,
        do_sample=False,
        use_cache=True,
        max_new_tokens=count,
        eos_token_id=config.eos_token_id,
        pad_token_id=getattr(target.tokenizer, "pad_token_id", 0),
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
    )


class DFlashProposal:
    def __init__(self, target, draft, features, prefix_length, native_prefix_tokens=0, branches=1):
        self.target, self.draft, self.features = target, draft, features
        self.prefix_length = prefix_length
        self.cache = DynamicCache()
        self.native_prefix_tokens = native_prefix_tokens

    def proposal_count(self, output, count):
        return 0 if output.shape[1] < self.native_prefix_tokens else count

    def __call__(self, output, count):
        current = self.features.get()
        committed = self.prefix_length + output.shape[1] - 1
        start = self.cache.get_seq_length()
        delta = committed - start
        if delta < 1 or delta > current.shape[1]:
            raise RuntimeError("Invalid accepted target-feature prefix")
        memory = current[:, :delta]
        positions = torch.arange(start, committed + count + 1, device=output.device)[None]
        anchor = self.target.llm.get_input_embeddings()(output[:, -1:])
        hidden = self.draft.text(memory, anchor, positions, cache=self.cache)
        self.cache.crop(committed)  # keep context only; noisy query KV is never committed
        return self.target.llm.get_output_embeddings()(hidden)


def keep_path(cache, features, seen, path, device):
    """Compact the packed suffix while leaving the accepted context in place."""
    end = seen + len(path)
    if path == list(range(len(path))):
        cache.crop(end)
    else:
        select = torch.tensor(path, device=device, dtype=torch.long)
        for slots in (cache.key_cache, cache.value_cache):
            for layer, kv in enumerate(slots):
                tail = kv[..., seen:, :]
                tail[..., : len(path), :].copy_(tail.index_select(-2, select))
                slots[layer] = kv[..., :end, :]
    cache._seen_tokens = end
    features.values = {key: value[:, path] for key, value in features.values.items()}
    return end


TREE_NODES = 64


def make_tree(logits, eos, budget=TREE_NODES):
    """Rank prefixes by cumulative log probability, normalized before top-k."""
    rows = logits[0]
    scores, ids = rows.float().log_softmax(-1).topk(min(budget + 1, rows.shape[-1]))
    table = torch.stack((ids.float(), scores), dim=-1).tolist()
    # The parent already predicts EOS, so a node for EOS would only verify text after it.
    levels = [[(int(token), score) for token, score in row if int(token) != eos] for row in table]
    queue, tokens, depths, parents = [], [], [], []

    def push(parent, depth, rank, parent_score):
        if depth < len(levels) and rank < len(levels[depth]):
            token, score = levels[depth][rank]
            heapq.heappush(queue, (-(parent_score + score), depth, rank, parent, token, parent_score))

    push(0, 0, 0, 0.0)
    while queue and len(tokens) < budget:
        score, depth, rank, parent, token, parent_score = heapq.heappop(queue)
        tokens.append(token)
        depths.append(depth + 1)
        parents.append(parent)
        push(parent, depth, rank + 1, parent_score)
        push(len(tokens), depth + 1, 0, -score)
    return tokens, depths, parents


def ancestor_mask(parents, device):
    """Each child sees its parent's path and itself. Parents precede children."""
    count = len(parents) + 1
    visible = np.zeros((count, count), dtype=bool)
    visible[0, 0] = True
    for node, parent in enumerate(parents, 1):
        visible[node] = visible[parent]
        visible[node, node] = True
    return torch.from_numpy(visible).to(device)


def follow_target(hidden, project, children, budget, eos):
    """Project the root first. Only project the remaining nodes after a hit."""
    tokens, path, node, rest = [], [0], 0, None
    pending = project(hidden[:, :1]).argmax(-1)
    for step in range(budget):
        if step:
            if rest is None:
                rest = project(hidden[:, 1:]).argmax(-1)
            pending = rest[:, node - 1 : node]
        token = int(pending)
        tokens.append(token)
        child = children.get((node, token))
        if child is not None:
            path.append(child)
        if token == eos or child is None:
            break
        node = child
    return tokens, path, pending


@torch.inference_mode()
def generate_tree(
    target,
    draft,
    embeddings,
    *,
    max_new_tokens,
    block_size,
    eos_token_id,
    native_prefix_tokens,
    tree_nodes=TREE_NODES,
):
    if target.training or embeddings.shape[0] != 1 or embeddings.shape[1] < 1 or max_new_tokens < 1:
        raise ValueError("D64 expects one nonempty request and a positive token budget")
    project = target.llm.get_output_embeddings()
    device = embeddings.device
    cache = DynamicCache()
    accepted = verifies = proposed = 0
    with TargetFeatures(target, draft.settings.text_layers) as features:
        output = target.llm_model(
            inputs_embeds=embeddings, past_key_values=cache, use_cache=True, return_dict=True
        )
        pending = project(output.last_hidden_state[:, -1:]).argmax(-1)
        ids = pending[0].tolist()
        seen = embeddings.shape[1]
        proposal = DFlashProposal(target, draft, features, seen, native_prefix_tokens, 1)
        while len(ids) < max_new_tokens and ids[-1] != eos_token_id:
            remaining = max_new_tokens - len(ids)
            # The drafter reads the last token and total output length.
            current = pending.expand(1, len(ids))
            depth = proposal.proposal_count(current, min(block_size, remaining))
            logits = proposal(current, depth)
            tokens, depths, parents = make_tree(logits, eos_token_id, tree_nodes)
            nodes = len(tokens)
            proposed += nodes
            visible = ancestor_mask(parents, device)
            mask = torch.zeros((1, 1, nodes + 1, seen + nodes + 1), device=device, dtype=target.dtype)
            mask[..., seen:].masked_fill_(~visible, torch.finfo(target.dtype).min)
            step = torch.tensor(
                [[ids[-1], *tokens], [seen, *(seen + depth for depth in depths)]],
                dtype=torch.long,
                device=device,
            )
            output = target.llm_model(
                input_ids=step[:1],
                attention_mask=mask,
                position_ids=step[1:],
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            verifies += 1
            children = {(parent, token): node for node, (parent, token) in enumerate(zip(parents, tokens), 1)}
            chunk, path, pending = follow_target(
                output.last_hidden_state, project, children, remaining, eos_token_id
            )
            ids.extend(chunk)
            accepted += len(path) - 1
            if len(ids) == max_new_tokens or ids[-1] == eos_token_id:
                break
            seen = keep_path(cache, features, seen, path, device)
    return torch.tensor([ids], device=device, dtype=torch.long), dict(
        target_prefills=1,
        draft_calls=verifies,
        verification_calls=verifies,
        native_steps=0,
        proposed=proposed,
        accepted=accepted,
        nodes=proposed,
        node_budget=tree_nodes,
        max_node_budget=tree_nodes,
        cuda_graphs=False,
        tree=True,
        backend="tree",
        verification_paths=1,
        native_prefix_tokens=native_prefix_tokens,
        output_tokens=len(ids),
        mean_committed_tokens_per_verification=(len(ids) - 1) / verifies if verifies else None,
        draft_token_acceptance_fraction=accepted / proposed if proposed else None,
    )
