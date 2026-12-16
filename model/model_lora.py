import torch
from torch import nn

class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank):
        super().__init__()
        self.rank = rank
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        self.lora_A.weight.data.normal_(mean=0.0, std=0.02)
        self.lora_B.weight.data.zero_()

    def forward(self, x):
        return self.lora_B(self.lora_A(x))

def apply_lora(model, rank=8):
    device = next(model.parameters()).device
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:  # 仅对方阵线性层应用 LoRA
            lora = LoRA(module.in_features, module.out_features, rank).to(device)


            setattr(module,"lora",lora)
            original_forward = module.forward

            def forward_with_lora(self, Layer1=original_forward,Layer2=lora):
                return Layer1(self) + Layer2(self)
            module.forward = forward_with_lora

def load_lora(model, path):
    device = next(model.parameters()).device
    state_dict = torch.load(path, map_location=device)
    state_dict = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }

    for name, module in model.named_modules():
        if hasattr(module, "lora"):
            lora_state = {
                k.replace(f"{name}.lora.", ""): v
                for k, v in state_dict.items()
                if f"{name}.lora." in k
            }
            module.lora.load_state_dict(lora_state)

def save_lora(model, path):
    raw_model = getattr(model, "_orig_mod", model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, "lora"):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {
                f"{clean_name}.lora.{k}": v for k, v in module.lora.state_dict().items()
            }

            state_dict.update(lora_state)
    torch.save(state_dict, path)