"""Check sharing, causal masks, head precision and checkpoint compatibility."""

import torch
from .cli import parser
from .native import digest
from .protocol import resolve_protocol
from .runtime import load_target, load_draft, parameter_report, require_experiment_output, write


@torch.inference_mode()
def main():
    args = parser("test").parse_args()
    if not args.draft_checkpoint or not args.output_dir:
        raise ValueError("Specify --draft-checkpoint and a fresh --output-dir")
    state = torch.load(args.draft_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    resolve_protocol(args, state)
    del state
    require_experiment_output(args.output_dir)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    target, metadata = load_target(args)
    draft = load_draft(target, args.draft_checkpoint, target_metadata=metadata)
    report = parameter_report(target, draft)
    assert report["within_five_percent"]
    assert not any(p.requires_grad for p in target.parameters())
    assert draft.image_head is target.mar.diffloss
    assert not any(k.startswith("image_head.") for k in draft.state_dict())
    assert not hasattr(draft, "text_head")
    assert all(p.dtype == torch.float32 for p in draft.gaussian.parameters())
    assert next(draft.core.parameters()).dtype == target.dtype
    device, dtype = target.device, target.dtype
    feature = torch.randn(
        1, 14, draft.settings.width * len(draft.settings.text_layers), device=device, dtype=dtype
    )
    answer = torch.randint(target.llm.config.vocab_size, (1, 10), device=device)
    anchors = torch.tensor([3, 8], device=device)
    embedding = target.llm.get_input_embeddings()
    calls = []
    hook = draft.core.register_forward_hook(lambda *unused: calls.append(1))
    try:
        hidden, labels, offsets, valid = draft.text_blocks(
            feature, answer, 4, anchors, embedding, full_output=True
        )
        assert hidden.shape[1] == 2 * draft.settings.block_size
        assert valid.sum(1).tolist() == [6, 1] and labels[0, -1] == 0
        before = draft.text_blocks(feature, answer, 4, anchors[:1], embedding)[0]
        changed = feature.clone()
        changed[:, 7:] += 9
        after = draft.text_blocks(changed, answer, 4, anchors[:1], embedding)[0]
        assert torch.equal(before, after), "Text queries read future teacher states"
        text_calls = len(calls)
        memory = torch.randn(2, 16, target.mar.decoder_embed_dim, device=device, dtype=dtype)
        tokens = torch.randn(2, 16, target.mar.diffloss.in_channels, device=device, dtype=dtype)
        mask = torch.zeros(2, 16, device=device, dtype=torch.bool)
        mask[:, 8:] = True
        selected = mask.clone()
        selected[:, 10:] = False
        before = draft.image(memory, tokens, mask, selected, 1, 64, (4, 4))
        changed = tokens.clone()
        changed[mask] += 9
        after = draft.image(memory, changed, mask, selected, 1, 64, (4, 4))
        assert torch.equal(before, after), "Image queries read unknown latent values"
        mean, variance = draft.gaussian(3 * before[:1] - 2 * before[1:])
        assert (
            torch.isfinite(mean).all() and torch.isfinite(variance).all() and (variance > 0).all()
        )
        assert text_calls > 0 and len(calls) > text_calls
    finally:
        hook.remove()
    report.update(
        completed=True,
        draft_sha256=digest(args.draft_checkpoint),
        shared_core_both_branches=True,
        target_frozen=True,
        text_future_mask=True,
        image_unknown_mask=True,
        full_query_block_near_eos=True,
        core_dtype=str(next(draft.core.parameters()).dtype),
        head_dtype="torch.float32",
    )
    write(args.output_dir / "check.json", report)
    print(report)


if __name__ == "__main__":
    main()
