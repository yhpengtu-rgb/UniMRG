"""DFlash proposals with causal target verification."""

import torch
from transformers import DynamicCache

from .model import TargetFeatures
from .text_verifier import _native_greedy, specialized_speculative_greedy


@torch.inference_mode()
def teacher_trajectory(target, embeddings, answer, layers):
    """Capture teacher features and labels for draft training."""
    if answer.shape[1] < 2:
        raise ValueError("Teacher response has no draft continuation")
    full = torch.cat((embeddings, target.llm.get_input_embeddings()(answer[:, :-1])), 1)
    with TargetFeatures(target, layers) as capture:
        target.llm_model(inputs_embeds=full, use_cache=False, return_dict=True)
        features = capture.get().cpu()
    return dict(features=features, answer=answer.cpu(), prefix_length=embeddings.shape[1])


class DFlashProposal:
    def __init__(self, target, draft, features, prefix_length, native_prefix_tokens=0, branches=1):
        self.target, self.draft, self.features = target, draft, features
        self.prefix_length = prefix_length
        self.cache = DynamicCache()
        self.native_prefix_tokens = native_prefix_tokens
        self.deferred = []

    def proposal_count(self, output, count):
        return 0 if output.shape[1] < self.native_prefix_tokens else count

    def __call__(self, output, count):
        self.last_logits = None
        current = self.features.get()
        if count == 0:
            self.deferred.append(current)
            return output.new_empty((1, 0))
        committed = self.prefix_length + output.shape[1] - 1
        start = self.cache.get_seq_length()
        delta = committed - start
        current = torch.cat((*self.deferred, current), 1) if self.deferred else current
        self.deferred.clear()
        if delta < 1 or delta > current.shape[1]:
            raise RuntimeError("Invalid accepted target-feature prefix")
        memory = current[:, :delta]
        positions = torch.arange(start, committed + count + 1, device=output.device)[None]
        anchor = self.target.llm.get_input_embeddings()(output[:, -1:])
        hidden = self.draft.text(memory, anchor, positions, cache=self.cache)
        self.cache.crop(committed)  # keep context only; noisy query KV is never committed
        logits = self.target.llm.get_output_embeddings()(hidden)
        self.last_logits = logits
        proposed = logits.argmax(-1)
        return proposed


@torch.inference_mode()
def generate_text(
    target,
    draft,
    embeddings,
    *,
    max_new_tokens=128,
    block_size=None,
    eos_token_id=None,
    native_prefix_tokens=0,
    branches=1,
    backend="tree"
):
    if backend not in ("parallel", "tree"):
        raise ValueError("Unsupported text backend")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if branches != 1:
        raise ValueError("Only one candidate tree or baseline chain is supported")
    if target.dllm:
        raise ValueError("V8 requires the original AR verifier")
    if native_prefix_tokens < 0:
        raise ValueError(
            "Native prefix routing requires the specialized verifier and a nonnegative length"
        )
    if target.training or embeddings.shape[0] != 1 or embeddings.shape[1] < 1:
        raise ValueError(
            "V8 text inference requires an eval target and one nonempty unpadded request"
        )
    if max_new_tokens == 0 or (backend == "parallel" and max_new_tokens <= 8):
        result = (
            _native_greedy(target, embeddings, max_new_tokens, eos_token_id)
            if max_new_tokens
            else torch.empty((1, 0), dtype=torch.long, device=embeddings.device)
        )
        return result, dict(
            target_prefills=int(max_new_tokens > 0),
            verification_calls=0,
            proposed=0,
            accepted=0,
            backend=backend,
            native_reference_route=True,
            route="native_short_budget",
            output_tokens=result.shape[1],
            mean_committed_tokens_per_verification=None,
            draft_token_acceptance_fraction=None,
        )
    if backend == "tree":
        from .text_tree import generate_tree

        return generate_tree(
            target,
            draft,
            embeddings,
            max_new_tokens=max_new_tokens,
            block_size=block_size or draft.settings.block_size,
            eos_token_id=eos_token_id,
            native_prefix_tokens=native_prefix_tokens,
        )
    with TargetFeatures(target, draft.settings.text_layers) as features:
        proposal = DFlashProposal(
            target, draft, features, embeddings.shape[1], native_prefix_tokens, branches
        )
        result, stats = specialized_speculative_greedy(
            target,
            embeddings,
            proposal,
            max_new_tokens=max_new_tokens,
            block_size=block_size or draft.settings.block_size,
            eos_token_id=eos_token_id,
        )
    stats["backend"] = backend
    stats["native_prefix_tokens"] = native_prefix_tokens
    stats["verification_paths"] = branches
    stats["selected_path_proposals"] = stats["proposed"]
    stats["output_tokens"] = result.shape[1]
    calls = stats["verification_calls"]
    stats["mean_committed_tokens_per_verification"] = (
        (result.shape[1] - 1) / calls if calls else None
    )
    stats["draft_token_acceptance_fraction"] = (
        stats["accepted"] / stats["proposed"] if stats["proposed"] else None
    )
    return result, stats
