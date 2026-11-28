"""Run a small, offline Yes/No baseline with Qwen3 on CPU."""

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1, help="Number of questions (default: 1).")
    parser.add_argument("--output", type=Path, help="Result JSONL path (default: a new file in data/results).")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not args.model_dir.is_dir():
        parser.error("--model-dir must point to an existing local model directory")
    if not args.dataset.is_file():
        parser.error("--dataset must point to a JSONL file")

    with args.dataset.open(encoding="utf-8") as dataset:
        questions = [json.loads(line) for line in islice((line for line in dataset if line.strip()), args.limit)]
    if not questions:
        parser.error("--dataset contains no questions")

    model_dir = args.model_dir.resolve()
    output_path = args.output
    if output_path is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        filename = f"{model_dir.name.lower()}-cpu-{len(questions)}q-{timestamp}.jsonl"
        output_path = Path(__file__).resolve().parents[1] / "data" / "results" / filename
    output_path = output_path.absolute()
    if output_path.exists() or output_path.is_symlink():
        parser.error(f"Result file already exists: {output_path}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(2)
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    ).to(device).eval()

    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=8,
        temperature=1.0,
        top_p=1.0,
        top_k=50,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )
    correct_count = format_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", buffering=1) as results, torch.inference_mode():
        print(f"Writing results to {output_path}", file=sys.stderr, flush=True)
        for item in questions:
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"{item['question']}\nAnswer with exactly Yes or No."}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            prompt_length = inputs["input_ids"].shape[-1]
            yes_id, = tokenizer.encode("Yes", add_special_tokens=False)
            no_id, = tokenizer.encode("No", add_special_tokens=False)
            end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

            def allowed_tokens(_batch_id, sequence):
                if sequence.shape[-1] == prompt_length:
                    return [yes_id, no_id]
                return [end_id]
            start = perf_counter()
            generated = model.generate(**inputs, generation_config=generation, prefix_allowed_tokens_fn=allowed_tokens,)
            generation_seconds = perf_counter() - start
            new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            trimmed = raw_text.strip()
            match = re.match(r"(?:Yes|No)\b", trimmed, flags=re.IGNORECASE)
            predicted = match.group().capitalize() if match else None
            correct = predicted == item["answer"]
            format_ok = trimmed in {"Yes", "No"}
            correct_count += correct
            format_count += format_ok
            result = json.dumps({
                "id": item["id"],
                "category": item["category"],
                "expected_answer": item["answer"],
                "raw_text": raw_text,
                "predicted_answer": predicted,
                "correct": correct,
                "format_ok": format_ok,
                "prompt_tokens": inputs["input_ids"].shape[-1],
                "generated_tokens": len(new_tokens),
                "generation_seconds": generation_seconds,
            }, ensure_ascii=False)
            print(result, file=results)
            print(result, flush=True)

    total = len(questions)
    print(
        f"CPU float32, {torch.get_num_threads()} threads, {total} questions, "
        f"accuracy {correct_count / total:.1%}, format compliance {format_count / total:.1%}",
        file=sys.stderr,
    )
    print(f"Results saved to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
