# -*- coding: utf-8 -*-
"""
Qwen2.5 (LLaMA-Factory) inference script
Designed for models trained with template: qwen.
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_data(path: Path) -> List[Dict[str, Any]]:
    """Load JSON or JSONL data and return a Python list"""
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                # If top-level is dict, wrap into a list
                return [loaded]
            elif isinstance(loaded, list):
                return loaded
            else:
                raise ValueError("JSON file must contain a list or a dictionary")
    else:
        raise ValueError("Input file must be .json or .jsonl")


def safe_serialize_gt(gt):
    """Safely serialize ground truth into a JSON-friendly string"""
    if isinstance(gt, str):
        try:
            obj = json.loads(gt)
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            return gt.replace("\n", " ").replace("\t", " ").strip()
    return json.dumps(gt, ensure_ascii=False)


def build_prompt(sample: Dict[str, Any], tokenizer) -> str:
    """Build prompt using the Qwen chat template"""
    instr = sample.get("instruction", "").strip()
    inp = sample.get("input", "").strip()
    user_msg = instr + ("\n" + inp if inp else "")
    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return text


def extract_last_json(text: str):
    """Search backward for the last complete JSON object in the text"""
    end_index = text.rfind("}")
    if end_index == -1:
        return None
    start_index = text.rfind("{", 0, end_index)
    if start_index == -1:
        return None
    json_str = text[start_index:end_index + 1].replace("\n", "")
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="results.txt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"Using device: {device}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code,
        local_files_only=True
    )

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True
    )
    model.eval()

    data_list = load_data(Path(args.input))
    print(f"Loaded {len(data_list)} samples from {args.input}")

    results = []

    with torch.inference_mode():
        for i in range(0, len(data_list), args.batch_size):
            batch = data_list[i:i + args.batch_size]
            prompts = [build_prompt(s, tokenizer) for s in batch]
            toks = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)

            # Recommended generation API usage in newer transformers
            outputs = model.generate(
                **toks,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id
            )

            for j, out in enumerate(outputs):
                decoded = tokenizer.decode(out, skip_special_tokens=True).strip()
                json_output = extract_last_json(decoded)
                if json_output is None:
                    json_output = decoded
                else:
                    json_output = json.dumps(json_output, ensure_ascii=False)

                gt = safe_serialize_gt(batch[j].get("output", ""))
                results.append(f"{json_output}\t{gt}")
                print(f"[{i+j+1}/{len(data_list)}] ✅ Done")

    with open(args.output, "w", encoding="utf-8") as f:
        for line in results:
            f.write(line + "\n")

    print(f"✅ All done! Results saved to: {args.output}")


if __name__ == "__main__":
    main()
