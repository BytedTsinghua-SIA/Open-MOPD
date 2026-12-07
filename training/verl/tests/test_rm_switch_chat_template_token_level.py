# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.workers.fsdp_workers import RewardModelWorker


def _cpu_unpad_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(attention_mask.reshape(-1), as_tuple=False).flatten()


def _cpu_pad_input(packed: torch.Tensor, indices: torch.Tensor, batch_size: int, seqlen: int) -> torch.Tensor:
    out = torch.zeros((batch_size * seqlen, *packed.shape[1:]), dtype=packed.dtype, device=packed.device)
    out[indices] = packed
    return out.view(batch_size, seqlen, *packed.shape[1:])


class _DummyTeacherTokenizer:
    """Minimal deterministic tokenizer whose chat template differs from the student's."""

    pad_token_id = 0
    eos_token_id = 99
    vocab_size = 100

    _VOCAB = {
        "<t_sys>": 10,
        "<t_usr>": 11,
        "<t_asst>": 12,
        "hello": 20,
        "world": 21,
        "foo": 22,
        "bar": 23,
        "baz": 24,
        "qux": 25,
    }

    def apply_chat_template(self, chat, add_generation_prompt=False, tokenize=False):
        assert tokenize is False
        parts = ["<t_sys>"]
        for msg in chat:
            if msg["role"] == "user":
                parts.extend(["<t_usr>", msg["content"]])
            elif msg["role"] == "assistant":
                parts.extend(["<t_asst>", msg["content"]])
        if add_generation_prompt:
            parts.append("<t_asst>")
        return " ".join(parts)

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        assert return_tensors == "pt"
        assert add_special_tokens is False
        ids = [self._VOCAB[tok] for tok in text.split()]
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _make_worker(config=None):
    return SimpleNamespace(
        rank=0,
        config=config or {},
        tokenizer=_DummyTeacherTokenizer(),
        input_tokenizer=None,
    )


def _make_batch(prompt_len=8, response_len=6):
    # Student uses pad_token_id = 1 to verify response pad normalization too.
    stu_pad = 1
    prompts = torch.tensor(
        [
            [stu_pad, stu_pad, stu_pad, stu_pad, stu_pad, 30, 31, 32],
            [stu_pad, stu_pad, stu_pad, stu_pad, 30, 31, 32, 33],
        ],
        dtype=torch.long,
    )
    prompt_mask = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    # Sample 0: short response (Lr=2, ends with EOS=99), right-padded to R=6.
    # Sample 1: full-length response (Lr=6).
    responses = torch.tensor(
        [
            [50, 99, stu_pad, stu_pad, stu_pad, stu_pad],
            [60, 61, 62, 63, 64, 99],
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    input_ids = torch.cat([prompts, responses], dim=-1)
    attention_mask = torch.cat([prompt_mask, response_mask], dim=-1)
    assert input_ids.shape == (2, prompt_len + response_len)

    raw_prompt = np.array(
        [
            [{"role": "user", "content": "hello world"}],
            [{"role": "user", "content": "foo bar baz"}],
        ],
        dtype=object,
    )
    return DataProto.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "responses": responses,
        },
        non_tensors={"raw_prompt": raw_prompt},
    )


def test_switch_chat_template_token_level_preserves_alignment_for_short_and_full_responses():
    data = _make_batch(prompt_len=8, response_len=6)
    worker = _make_worker()

    rm_data = RewardModelWorker._switch_chat_template_token_level(worker, data)
    rm_input_ids = rm_data.batch["input_ids"]
    rm_attention_mask = rm_data.batch["attention_mask"]
    rm_position_ids = rm_data.batch["position_ids"]
    rm_responses = rm_data.batch["responses"]

    response_len = 6
    assert rm_input_ids.shape == (2, 14)
    assert rm_attention_mask.shape == (2, 14)
    assert rm_position_ids.shape == (2, 14)
    assert rm_responses.shape == (2, response_len)

    # Response section always sits at [-response_len:] and matches rm_responses.
    assert torch.equal(rm_input_ids[:, -response_len:], rm_responses)
    assert torch.equal(rm_attention_mask[:, -response_len:], data.batch["attention_mask"][:, -response_len:])

    # Valid response tokens (including EOS) are preserved verbatim; pad slots use target pad_token_id.
    assert rm_responses[0].tolist() == [50, 99, 0, 0, 0, 0]
    assert rm_responses[1].tolist() == [60, 61, 62, 63, 64, 99]

    # Prompt is left-padded so the last prompt token (<t_asst>=12) sits right at -response_len - 1.
    assert rm_input_ids[0, :8].tolist() == [0, 0, 0, 10, 11, 20, 21, 12]
    assert rm_attention_mask[0, :8].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert rm_input_ids[1, :8].tolist() == [0, 0, 10, 11, 22, 23, 24, 12]
    assert rm_attention_mask[1, :8].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]

    # Position IDs advance contiguously across the prompt -> response boundary.
    for row in range(2):
        assert rm_position_ids[row, -response_len].item() == rm_position_ids[row, -response_len - 1].item() + 1


def test_switch_chat_template_token_level_rmpad_next_token_and_topk_alignment():
    """Verify alignment under RewardModelWorker._forward_micro_batch's use_remove_padding=True path."""
    data = _make_batch(prompt_len=8, response_len=6)
    worker = _make_worker()
    rm_data = RewardModelWorker._switch_chat_template_token_level(worker, data)

    input_ids = rm_data.batch["input_ids"]
    attention_mask = rm_data.batch["attention_mask"]
    responses = rm_data.batch["responses"]
    batch_size, seqlen = input_ids.shape
    response_len = responses.shape[-1]
    response_mask = attention_mask[:, -response_len:]

    # Reproduce _forward_micro_batch's exact unpad -> roll -> pad -> slice [-R-1:-1] logic on CPU.
    indices = _cpu_unpad_indices(attention_mask)
    input_ids_rmpad = input_ids.reshape(-1)[indices].unsqueeze(0)  # (1, total_nnz)
    input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1).squeeze(0)  # (total_nnz,)
    full_rolled = _cpu_pad_input(input_ids_rmpad_rolled, indices, batch_size, seqlen)
    sliced_labels = full_rolled[:, -response_len - 1 : -1]

    # For every valid response token (mask == 1), the teacher's next-token label matches responses[i, t].
    valid = response_mask == 1
    assert torch.equal(sliced_labels[valid], responses[valid])

    # Reproduce student_top_k_ids packing/unpacking alignment at [-R-1:-1].
    k_s = 3
    student_top_k_ids = torch.arange(batch_size * response_len * k_s, dtype=torch.long).view(
        batch_size, response_len, k_s
    )
    full_student_top_k_ids = torch.zeros((batch_size, seqlen, k_s), dtype=torch.long)
    full_student_top_k_ids[:, -response_len - 1 : -1, :] = student_top_k_ids
    packed_top_k_ids = full_student_top_k_ids.reshape(-1, k_s)[indices]
    unpacked_top_k_ids = _cpu_pad_input(packed_top_k_ids, indices, batch_size, seqlen)
    sliced_top_k_ids = unpacked_top_k_ids[:, -response_len - 1 : -1, :]

    assert torch.equal(sliced_top_k_ids[valid], student_top_k_ids[valid])


def test_switch_chat_template_token_level_truncates_long_prompt_without_shifting_response():
    data = _make_batch(prompt_len=8, response_len=6)
    # Prompt after template for sample 1 has 6 tokens; cap total max_length=10 -> prompt_max_length=4.
    worker = _make_worker(config={"max_length": 10, "truncation": "left"})

    rm_data = RewardModelWorker._switch_chat_template_token_level(worker, data)
    rm_input_ids = rm_data.batch["input_ids"]
    rm_responses = rm_data.batch["responses"]

    assert rm_input_ids.shape == (2, 10)
    # Left truncation keeps the tail of the prompt including <t_asst>=12 right before resp_0.
    assert rm_input_ids[1, :4].tolist() == [22, 23, 24, 12]
    assert torch.equal(rm_input_ids[:, -6:], rm_responses)


def test_switch_chat_template_token_level_rejects_invalid_max_length():
    data = _make_batch(prompt_len=8, response_len=6)
    worker = _make_worker(config={"max_length": 6})

    with pytest.raises(ValueError, match="must be greater than response_length"):
        RewardModelWorker._switch_chat_template_token_level(worker, data)
