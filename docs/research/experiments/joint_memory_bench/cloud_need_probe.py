import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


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
}


def choose_frames(directory, weights, precision, threads, device="cpu"):
    torch.set_num_threads(threads)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model = AutoModelForImageTextToText.from_pretrained(weights, local_files_only=True, dtype=precision)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True, use_fast=True)
    if hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False
    token_ids = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in CHOICES]
    if any(len(tokens) != 1 for tokens in token_ids):
        raise ValueError("The probe needs one token per answer letter")
    ids = [tokens[0] for tokens in token_ids]
    prompts = {name: processor.apply_chat_template([{
        "role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}],
    }], add_generation_prompt=True) for name, prompt in PROMPTS.items()}

    @torch.inference_mode()
    def logits(image, prompt):
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        inputs = {name: value.to(device, dtype=precision) if value.is_floating_point() else value.to(device)
                  for name, value in inputs.items()}
        # Copy the scores synchronously so wall time includes the accelerator forward pass.
        output = model(**inputs, logits_to_keep=1, use_cache=False).logits
        return output[0, -1, ids].float().cpu()

    files = sorted(directory.glob("*_preview.png"))
    if not files:
        raise ValueError("No blinded preview images were found")
    blank_prior = {}
    result = {}
    for path in files:
        case = path.stem.removesuffix("_preview")
        with Image.open(path) as image:
            picture = image.convert("RGB")
        rows = {}
        for name, prompt in prompts.items():
            # Calibrate the letter preference on the same image size without visual content.
            key = name, picture.size
            if key not in blank_prior:
                blank_prior[key] = logits(Image.new("RGB", picture.size, (127, 127, 127)), prompt)
            start = perf_counter()
            observed = logits(picture, prompt)
            elapsed = perf_counter() - start
            corrected = observed - blank_prior[key]
            rows[name] = {"raw": CHOICES[int(observed.argmax())], "choice": CHOICES[int(corrected.argmax())],
                          "logits": corrected.tolist(), "seconds": elapsed}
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
    args = parser.parse_args()
    choices = choose_frames(args.directory, args.weights, getattr(torch, args.precision), args.threads, args.device)
    sealed = json.loads((args.directory / "sealed.json").read_text(encoding="utf-8"))
    result = {"model": args.weights.name, "precision": args.precision, "threads": args.threads,
              "device": args.device, "cases": attach_labels(choices, sealed)}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
