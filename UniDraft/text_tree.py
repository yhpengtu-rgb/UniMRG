"""Greedy target verification with separate draft depth and tree width."""

import heapq

import torch
from transformers import DynamicCache

from .model import TargetFeatures
from .text import DFlashProposal


TREE_NODES = 32


def make_tree(logits, eos, budget=TREE_NODES):
    """Expand prefixes by score, queuing only the best unvisited sibling."""
    scores, ids = logits[0].topk(min(budget + 1, logits.shape[-1]))
    table = torch.stack((ids.float(), scores.float().log_softmax(-1)), dim=-1).tolist()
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
    paths = [1]
    for node, parent in enumerate(parents, 1):
        paths.append(paths[parent] | (1 << node))
    return torch.tensor(
        [[bool(path & (1 << node)) for node in range(len(paths))] for path in paths],
        dtype=torch.bool,
        device=device,
    )


def follow_target(predictions, children, budget, eos):
    """Keep following the target argmax until the path, budget, or response ends."""
    values = predictions[0].tolist()
    tokens, path, node = [], [0], 0
    for _ in range(budget):
        token = values[node]
        tokens.append(token)
        pending = predictions[:, node : node + 1]
        child = children.get((node, token))
        if child is not None:
            path.append(child)
        if token == eos or child is None:
            break
        node = child
    return tokens, path, pending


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
                tail[..., :len(path), :].copy_(tail.index_select(-2, select))
                slots[layer] = kv[..., :end, :]
    cache._seen_tokens = end
    features.values = {key: value[:, path] for key, value in features.values.items()}
    return end


@torch.inference_mode()
def generate_tree(
    target, draft, embeddings, *, max_new_tokens, block_size, eos_token_id, native_prefix_tokens
):
    project = target.llm.get_output_embeddings()
    device = embeddings.device
    cache = DynamicCache()
    draft_calls = accepted = verifies = proposed = 0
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
            proposal(current, depth)
            verifies += 1
            if depth == 0:
                output = target.llm_model(
                    input_ids=pending, past_key_values=cache, use_cache=True, return_dict=True
                )
                pending = project(output.last_hidden_state).argmax(-1)
                ids.extend(pending[0].tolist())
                seen += 1
                continue
            draft_calls += 1
            tokens, depths, parents = make_tree(proposal.last_logits, eos_token_id)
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
                input_ids=step[:1], attention_mask=mask, position_ids=step[1:],
                past_key_values=cache, use_cache=True, return_dict=True,
            )
            predictions = project(output.last_hidden_state).argmax(-1)
            children = {(parent, token): node for node, (parent, token) in enumerate(zip(parents, tokens), 1)}
            chunk, path, pending = follow_target(predictions, children, remaining, eos_token_id)
            ids.extend(chunk)
            accepted += len(path) - 1
            if len(ids) == max_new_tokens or ids[-1] == eos_token_id:
                break
            seen = keep_path(cache, features, seen, path, device)
    return torch.tensor([ids], device=device, dtype=torch.long), dict(
        target_prefills=1,
        draft_calls=draft_calls,
        verification_calls=verifies,
        proposed=proposed,
        accepted=accepted,
        nodes=proposed,
        node_budget=TREE_NODES,
        cuda_graphs=False,
        tree=True,
        backend="tree",
        verification_paths=1,
        native_prefix_tokens=native_prefix_tokens,
        output_tokens=len(ids),
        mean_committed_tokens_per_verification=(len(ids) - 1) / verifies if verifies else None,
        draft_token_acceptance_fraction=accepted / proposed if proposed else None,
    )
