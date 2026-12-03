import torch
import cs336_basics.model as model

from cs336_basics.train import resolve_device, set_seed, load_dataset

def main():
    device = resolve_device('mps')
    set_seed(2005)

    train = load_dataset("data/TinyStoriesV2-GPT4-train.bin",context_length=128)
    valid = load_dataset("data/TinyStoriesV2-GPT4-valid.bin",context_length=128)

    transformer = model.TransformerLm(
        vocab_size=10000,
        context_length=128,
        num_layers=2,
        d_model=128,
        num_heads=4,
        d_ff=384,
        theta=10000.0,
        device=device
    )

    adamw = model.AdamW(
        transformer.parameters(),
        lr=0.001,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0
    )

    x, y = model.data_loading(x=train,batch_size=4,context_length=128,device=device)
    transformer.train()
    for iteration in range(500):

        logits = transformer(x)
        loss = model.cross_entropy(logits, y)
        adamw.zero_grad()
        loss.backward()
        model.gradient_clipping(parameters=transformer.parameters(), maximum_norm=1.0)
        adamw.step()

        if (iteration+1)%50 == 0:
            print(f"Step {iteration + 1}: {loss.item():.6f}")

if __name__ == "__main__":
    main()