import argparse
import base64
import io
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from PIL import Image


CHOICES = "ABCDE"
PROMPTS = {
    "evidence": (
        "These four small previews, labeled A to D, are the observations a video memory server has received. "
        "Which single preview should be requested at better quality to resolve an uncertain action or object state "
        "that the other previews do not already show? Prefer short, distinctive evidence about what happened. "
        "If none has such a gap choose E. Reply with one letter A, B, C, D, or E."
    ),
    "appearance": (
        "These four small previews are labeled A to D. Which single preview would benefit most from a clearer "
        "version judging only its visual appearance, blur, and missing detail? If none, choose E. "
        "Reply with one letter A, B, C, D, or E."
    ),
    "event": (
        "These four chronological observations are labeled A to D. A video memory has room for one frame. "
        "Choose the frame that uniquely shows a short action or an informative change of object state. "
        "Judge what happened, regardless of blur. If none shows distinctive evidence, choose E. "
        "Reply with one letter A, B, C, D, or E."
    ),
}
DEFAULT_PROMPTS = ("evidence", "appearance")


def choose_frames(directory, weights, precision, threads, device="cpu", *, condition="preview",
                  prompt_names=DEFAULT_PROMPTS):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(threads)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = getattr(torch, precision) if isinstance(precision, str) else precision
    model = AutoModelForImageTextToText.from_pretrained(weights, local_files_only=True, dtype=dtype)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True, use_fast=True)
    if hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    token_ids = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in CHOICES]
    if any(len(tokens) != 1 for tokens in token_ids):
        raise ValueError("The probe needs one token per answer letter")
    ids = [tokens[0] for tokens in token_ids]
    prompts = {name: processor.apply_chat_template([{
        "role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[name]}],
    }], add_generation_prompt=True) for name in prompt_names}

    @torch.inference_mode()
    def logits(image, name):
        inputs = processor(text=prompts[name], images=[image], return_tensors="pt")
        inputs = {name: value.to(device, dtype=dtype) if value.is_floating_point() else value.to(device)
                  for name, value in inputs.items()}
        # Copy the scores synchronously so wall time includes the accelerator forward pass.
        output = model(**inputs, logits_to_keep=1, use_cache=False).logits
        return output[0, -1, ids].float().tolist()

    return rank_requests(directory, condition, prompt_names, logits)


def llama_scores(port):
    if not 0 < port <= 65535:
        raise ValueError("Select a valid loopback port")

    def post(path, arguments):
        request = Request(f"http://127.0.0.1:{port}{path}", json.dumps(arguments).encode("utf-8"),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    tokens = [post("/tokenize", {"content": letter, "add_special": False})["tokens"] for letter in CHOICES]
    if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != len(CHOICES):
        raise ValueError("The probe needs distinct single-token answer letters")
    bias = {str(ids[0]): 100 for ids in tokens}

    def logits(image, name):
        output = io.BytesIO()
        image.save(output, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
        response = post("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": PROMPTS[name]},
        ]}], "temperature": 0, "max_tokens": 1, "cache_prompt": False, "logit_bias": bias,
            "logprobs": True, "top_logprobs": len(CHOICES)})
        options = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        scores = {item["token"]: item["logprob"] for item in options}
        if set(scores) != set(CHOICES) or not all(map(isfinite, scores.values())):
            raise ValueError("The server must return finite scores for all five exact answer tokens")
        return [scores[letter] for letter in CHOICES]

    return logits


def rank_requests(directory, condition, prompt_names, logits):
    suffix = f"_{condition}"
    files = sorted(directory.glob(f"*{suffix}.png"))
    if not files:
        raise ValueError(f"No blinded {condition} images were found")

    blank_prior = {}
    result = {}
    for path in files:
        case = path.stem.removesuffix(suffix)
        with Image.open(path) as image:
            picture = image.convert("RGB")
        rows = {}
        for name in prompt_names:
            # Calibrate the letter preference on the same image size without visual content.
            key = name, picture.size
            if key not in blank_prior:
                blank_prior[key] = logits(Image.new("RGB", picture.size, (127, 127, 127)), name)
            start = perf_counter()
            observed = logits(picture, name)
            elapsed = perf_counter() - start
            corrected = [value - prior for value, prior in zip(observed, blank_prior[key], strict=True)]
            raw = max(range(len(CHOICES)), key=observed.__getitem__)
            choice = max(range(len(CHOICES)), key=corrected.__getitem__)
            rows[name] = {"raw": CHOICES[raw], "choice": CHOICES[choice],
                          "logits": corrected, "seconds": elapsed}
        result[case] = rows
        print(case, {name: row["choice"] for name, row in rows.items()}, flush=True)
    return result


def attach_labels(choices, sealed):
    labels = {r["case"]: r for r in sealed}
    if set(labels) != set(choices):
        raise ValueError("The scored cases differ from the sealed labels")
    cases = []
    for identifier, outputs in choices.items():
        label = labels[identifier]
        hit = label["hit"]
        if len(hit) != 4 or label["control"] not in CHOICES[:4]:
            raise ValueError("Expected four sealed positions and a motion control")
        for row in outputs.values():
            row["hit"] = row["choice"] != "E" and hit[CHOICES.index(row["choice"])]
            row["raw_hit"] = row["raw"] != "E" and hit[CHOICES.index(row["raw"])]
        cases.append({"case": identifier, "dataset": label["dataset"], "has_opportunity": any(hit),
                      "motion_hit": hit[CHOICES.index(label["control"])], "model": outputs})
    return cases


def main():
    parser = argparse.ArgumentParser(description="Measure question-blind cloud requests on frozen preview windows.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--condition", choices=("preview", "detail"), default="preview")
    parser.add_argument("--prompt", choices=tuple(PROMPTS), action="append")
    parser.add_argument("--llama-port", type=int, help="Use an existing llama.cpp server on this loopback port")
    args = parser.parse_args()
    names = tuple(dict.fromkeys(args.prompt)) if args.prompt else DEFAULT_PROMPTS
    if args.llama_port is None:
        choices = choose_frames(args.directory, args.weights, args.precision, args.threads, args.device,
                                condition=args.condition, prompt_names=names)
    else:
        choices = rank_requests(args.directory, args.condition, names, llama_scores(args.llama_port))
    sealed = json.loads((args.directory / "sealed.json").read_text(encoding="utf-8"))
    result = {"model": args.weights.name, "precision": args.precision, "threads": args.threads,
              "device": args.device, "condition": args.condition, "cases": attach_labels(choices, sealed)}
    if args.llama_port is not None:
        result["backend"] = "llama.cpp"
        result.pop("precision")
        result.pop("threads")
        result.pop("device")
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
