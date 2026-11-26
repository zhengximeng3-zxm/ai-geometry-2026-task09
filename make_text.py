"""Generate reusable CLIP class embeddings from the official OpenAI B/32 checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizer

from encoder import LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="local")
    weights = Path(parser.parse_args().weights)
    torch.set_num_threads(4)
    tokenizer = CLIPTokenizer.from_pretrained(weights, local_files_only=True)
    config = CLIPTextConfig.from_pretrained(weights, local_files_only=True)
    model = CLIPTextModelWithProjection(config)
    state = torch.load(
        weights / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
    model.eval()
    prompts = [
        template.format(label)
        for label in LABELS
        for template in ["a {}", "a 3D model of a {}", "a photo of a {}"]
    ]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = torch.nn.functional.normalize(model(**inputs).text_embeds, dim=-1)
        vectors = torch.nn.functional.normalize(
            vectors.reshape(len(LABELS), 3, -1).mean(1), dim=-1
        )
    np.save(Path(__file__).with_name("text_b32.npy"), vectors.numpy())
    print("CLIP text vectors:", vectors.shape)


if __name__ == "__main__":
    main()
