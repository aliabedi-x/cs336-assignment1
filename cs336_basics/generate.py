import torch
import cs336_basics.model as model 
import math
from cs336_basics.pretokenization_example import Tokenizer
from cs336_basics.train import resolve_device


def decode_one_token(transformer, input_ids, temp=1.0, top_p=1):
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("Temperature must be finite and positive")
    transformer.eval() 
    with torch.no_grad():
        logits = transformer(input_ids) # shape: (B,T,V)
        last_logit = logits[:, -1, :]
        last_logit = last_logit / temp # This is Temperature Scaling
        probs = model.softmax(last_logit, dim=-1)
        sampling = top_p_sampling(probs, top_p)
    return sampling

def top_p_sampling(probs, top_p):
    if not (0 < top_p <= 1):
        raise ValueError("top_p must be in (0, 1]")
    if top_p == 1.0:
        return torch.multinomial(probs, num_samples=1)
    
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    sums = torch.cumsum(sorted_probs, dim=-1)

    mask = sums<top_p
    mask[...,1:] = mask[..., :-1].clone()
    mask[...,0] = True

    masked_probs = sorted_probs.masked_fill(~mask,0)
    renormalize = masked_probs/torch.sum(masked_probs, keepdim=True, dim=-1)
    sampling = torch.multinomial(renormalize, num_samples=1)
    corrected = torch.gather(sorted_indices, -1, sampling)

    return corrected

def generate(transformer,input_ids: torch.Tensor,context_length: int,max_new_tokens: int, eot_id: int, temp: float = 1.0,top_p: float = 1.0):
    transformer.eval()
    with torch.no_grad():
        seq = input_ids
        for _ in range(max_new_tokens):
            next_input_ids = seq[:, -context_length:]
            next_token = decode_one_token(transformer, next_input_ids, temp=temp, top_p=top_p)
            seq = torch.cat((seq, next_token), dim=-1)
            if next_token.item() == eot_id:
                break
    return seq

def main(text):
    torch.manual_seed(42)
    device = resolve_device("mps")

    tokenizer = Tokenizer.from_files(
        "data/TinyStoriesV2-GPT4-train.pkl",
        special_tokens=["<|endoftext|>"]
    )

    transformer = model.TransformerLm(
        vocab_size=10000,
        context_length=256,
        num_layers=4,
        d_model=512,
        num_heads=16,
        d_ff=1344,
        theta=10000.0,
        device=device,
        norm_type="rmsnorm",
        norm_position="pre",
        position_encoding="rope",
        ffn_type="swiglu"
    )

    checkpoint = torch.load(
        "/checkpoints/E08_full_tinystories_step_40000.pt",
        map_location=device
    )

    transformer.load_state_dict(checkpoint["model_data"])

    token_ids = tokenizer.encode(text)

    input_ids = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    output_ids = generate(
        transformer=transformer,
        input_ids=input_ids,
        eot_id=tokenizer.ids[b"<|endoftext|>"],
        context_length=256,
        max_new_tokens=200,
        temp=0.8,
        top_p=0.9
    )

    gen_text = tokenizer.decode(
        output_ids.squeeze(0).tolist()
    )

    return gen_text

if __name__ == "__main__":
    prompts = [
        "Once upon a time,",
        "One day, a little girl found a mysterious box",
        "Tom was very sad because"
    ]

    for prompt in prompts:
        print(f"\nPrompt: {prompt}")
        print(main(prompt))
        print("-" * 60)