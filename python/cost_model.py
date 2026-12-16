"""cost_model.py: the tuner's cost model in PyTorch, loaded from the folder a training run saves (models/<kernel>/:
model.safetensors, config.json, dictionary.json). Given a shape, it writes a setting of the kernel's other knobs, the one
it takes to run fastest, without timing anything.

The training runs on the project's own CUDA kernels because its speed matters; using a trained model does not, so this
file builds the same model from PyTorch's own layers and loads the saved weights into them.

    python python/cost_model.py --model models/attention_output_8bit_baseline --shape 16384 4736 832

From Python:

    from cost_model import CostModel
    cost_model = CostModel.load("models/attention_output_8bit_baseline")
    setting, choices = cost_model.fill_setting(m=16384, n=4736, k=832)

A setting goes in as a row of tokens, as the training's tokenizer makes it: one for the kernel, one for each knob in
config.json's knob_names, then one for each field dictionary.json names, those known before a run first. A size (m, n,
k) has one token id, and its size goes in as a number times a learned row: (log2(size) - size_log2_mean) /
size_log2_spread. Every other knob, until the model fills it in, and every field, which a setting that has not run
cannot know, goes in as its hidden token. The model is a pre-norm transformer encoder (nn.TransformerEncoderLayer with
norm_first) with no mask, since a row's tokens are a set. Its category head gives each token a logit for each value of
each knob, and at a hidden knob the softmax over its own knob's values is the model's choice. It fills the knobs in one
at a time, as the training's validation does: each pass writes the hidden knob whose likeliest value it is surest of,
so a knob that depends on another is written once the other is.

The GPU runs every product in 8 bits (FP8 E4M3); PyTorch runs them in float32, so the chances differ from the
training's by about the 8-bit rounding, which can now and then change a close choice.
"""
import argparse
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MODEL_FILE_NAME = "model.safetensors"
CONFIG_FILE_NAME = "config.json"
DICTIONARY_FILE_NAME = "dictionary.json"
HIDDEN_TOKEN_NAME = "hidden"        # the key of a knob's, a category's or a number's hidden token in dictionary.json
FIELD_SIDE_NAMES = ("input", "hidden")   # dictionary.json's sides of the fields, known before a run and only after
MLP_WIDTH_FACTOR = 4                # the MLP's hidden width, in embedding_dims

# The saved tensors' names, the CUDA model's fields, and the PyTorch layers' names they load into. <b> is a block.
BLOCK_TENSOR_NAMES = {
    "ln1.weight": "norm1.weight", "ln1.bias": "norm1.bias",
    "qkv.weight": "self_attn.in_proj_weight", "qkv.bias": "self_attn.in_proj_bias",
    "attention_out.weight": "self_attn.out_proj.weight", "attention_out.bias": "self_attn.out_proj.bias",
    "ln2.weight": "norm2.weight", "ln2.bias": "norm2.bias",
    "mlp_up.weight": "linear1.weight", "mlp_up.bias": "linear1.bias",
    "mlp_down.weight": "linear2.weight", "mlp_down.bias": "linear2.bias",
}
OTHER_TENSOR_NAMES = {
    "embedding_table": "embedding_table.weight", "value_weight": "value_weight.weight",
    "lnf.weight": "lnf.weight", "lnf.bias": "lnf.bias",
    "readout.weight": "readout.weight", "readout.bias": "readout.bias",
    "category.weight": "category.weight", "category.bias": "category.bias",
}


def gelu_tanh(x):
    """GPT-2's tanh GELU, as the CUDA kernels use."""
    return F.gelu(x, approximate="tanh")


class CostModel(nn.Module):
    """The cost model: a row of tokens in, each token's logits for every knob value out. Its tokenizer and config come
    with it."""

    def __init__(self, config, dictionary):
        """Makes the model with config.json's sizes and random weights; CostModel.load gives a trained one."""
        super().__init__()
        self.config, self.dictionary = config, dictionary
        self.knob_names = config["knob_names"]
        # The category head's rows: each knob's values, one knob's after another's in dictionary.json's order.
        self.category_rows = {}
        category_count = 0
        for knob_name, knob_json in dictionary["knobs"].items():
            if isinstance(knob_json, int):
                continue
            value_names = [name for name in knob_json if name != HIDDEN_TOKEN_NAME]
            self.category_rows[knob_name] = (category_count, value_names)
            category_count += len(value_names)
        self.category_count = category_count
        embedding_dim, epsilon = config["embedding_dim"], config["layer_norm_epsilon"]
        self.embedding_table = nn.Embedding(config["vocab_size"], embedding_dim)
        self.value_weight = nn.Embedding(config["vocab_size"], embedding_dim)
        block = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=embedding_dim // config["head_size"],
            dim_feedforward=MLP_WIDTH_FACTOR * embedding_dim, dropout=0.0, activation=gelu_tanh,
            layer_norm_eps=epsilon, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, num_layers=config["block_count"], enable_nested_tensor=False)
        self.lnf = nn.LayerNorm(embedding_dim, eps=epsilon)
        self.readout = nn.Linear(embedding_dim, embedding_dim)
        self.category = nn.Linear(embedding_dim, category_count)

    @classmethod
    def load(cls, folder, device="cpu"):
        """Gives the trained model from a saved folder, its weights in float32 on `device`, ready to fill in settings."""
        with open(os.path.join(folder, CONFIG_FILE_NAME)) as config_file:
            config = json.load(config_file)
        with open(os.path.join(folder, DICTIONARY_FILE_NAME)) as dictionary_file:
            dictionary = json.load(dictionary_file)
        cost_model = cls(config, dictionary)
        saved_tensors = load_file(os.path.join(folder, MODEL_FILE_NAME))
        state_dict = {}
        for saved_name, tensor in saved_tensors.items():
            state_dict[cls.rename_tensor(saved_name)] = tensor.float()
        # The CUDA model pads the category bias to a multiple of 4 values, for AdamW; the first ones are used.
        state_dict["category.bias"] = state_dict["category.bias"][:cost_model.category_count]
        cost_model.load_state_dict(state_dict)
        return cost_model.to(device).eval()

    @staticmethod
    def rename_tensor(saved_name):
        """Gives the PyTorch layer's name for a tensor model.safetensors names."""
        if saved_name.startswith("blocks."):
            _, block_index, tensor_name = saved_name.split(".", 2)
            return f"blocks.layers.{block_index}.{BLOCK_TENSOR_NAMES[tensor_name]}"
        return OTHER_TENSOR_NAMES[saved_name]

    def forward(self, token_ids, token_values):
        """Gives each token's logits {rows, tokens, categories} from the rows' token ids and token values
        {rows, tokens}."""
        tokens = self.embedding_table(token_ids) + token_values.unsqueeze(-1) * self.value_weight(token_ids)
        rows = self.blocks(tokens)
        hidden = gelu_tanh(self.readout(self.lnf(rows)))
        return self.category(hidden)

    # ---- a setting to tokens ----

    def tokenize(self, setting, hidden_knob_names):
        """Gives one setting's row as token ids and token values {1, tokens}: the kernel, the knobs in config.json's
        order, a hidden knob as its hidden token, then every field as its hidden token. A setting is a dict of the
        shown knobs' values."""
        knobs_json = self.dictionary["knobs"]
        token_ids = [self.dictionary["kernel"][self.config["kernel"]]]
        token_values = [0.0]
        for knob_name in self.knob_names:
            knob_json = knobs_json[knob_name]
            if isinstance(knob_json, int):
                # a size: one token id, and its size normalized
                token_ids.append(knob_json)
                token_values.append((math.log2(setting[knob_name]) - self.config["size_log2_mean"])
                                    / self.config["size_log2_spread"])
            elif knob_name in hidden_knob_names:
                token_ids.append(knob_json[HIDDEN_TOKEN_NAME])
                token_values.append(0.0)
            else:
                token_ids.append(knob_json[str(setting[knob_name])])
                token_values.append(0.0)
        # The setting has not run, so no field is known: the categories then the numbers of each side.
        for side_name in FIELD_SIDE_NAMES:
            for category_json in self.dictionary["categories"][side_name].values():
                token_ids.append(category_json[HIDDEN_TOKEN_NAME])
                token_values.append(0.0)
            for group_json in self.dictionary["numbers"][side_name].values():
                for number_json in group_json.values():
                    token_ids.append(number_json[HIDDEN_TOKEN_NAME])
                    token_values.append(0.0)
        device = self.embedding_table.weight.device
        return (torch.tensor([token_ids], dtype=torch.long, device=device),
                torch.tensor([token_values], dtype=torch.float32, device=device))

    # ---- filling in a setting ----

    @torch.no_grad()
    def fill_setting(self, m, n, k):
        """Gives the setting the model writes for this shape, a dict of every knob's value, and its choices in the
        order it made them, each (knob, value, the chance the model gave it)."""
        setting = {"m": m, "n": n, "k": k}
        hidden_knob_names = [name for name in self.knob_names if name in self.category_rows]
        choices = []
        while hidden_knob_names:
            token_ids, token_values = self.tokenize(setting, hidden_knob_names)
            logits = self(token_ids, token_values)[0]
            # The knob the model is surest of: the one whose likeliest value has the highest chance.
            surest_choice = None
            for knob_name in hidden_knob_names:
                # A row's knobs come after the kernel's token.
                knob_place = 1 + self.knob_names.index(knob_name)
                first_row, value_names = self.category_rows[knob_name]
                chances = torch.softmax(logits[knob_place, first_row:first_row + len(value_names)], dim=0)
                chance, value_index = chances.max(dim=0)
                if surest_choice is None or chance.item() > surest_choice[2]:
                    surest_choice = (knob_name, int(value_names[value_index.item()]), chance.item())
            knob_name, knob_value, chance = surest_choice
            setting[knob_name] = knob_value
            hidden_knob_names.remove(knob_name)
            choices.append(surest_choice)
        return {name: setting[name] for name in self.knob_names}, choices


def main():
    """Prints the setting the model writes for one shape, and the order it filled the knobs in."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the model's folder, such as models/qkv_8bit_baseline")
    parser.add_argument("--shape", required=True, type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    cost_model = CostModel.load(arguments.model, arguments.device)
    m, n, k = arguments.shape
    setting, choices = cost_model.fill_setting(m, n, k)
    print(f"{cost_model.config['kernel']} at m {m} n {n} k {k}, model of step {cost_model.config['step']}:")
    print("  " + " | ".join(f"{name} {setting[name]}" for name in cost_model.knob_names))
    print("filled in, in this order:")
    for rank, (knob_name, knob_value, chance) in enumerate(choices, start=1):
        print(f"{rank:3d}. {knob_name} {knob_value}, chance {100 * chance:.1f}%")


if __name__ == "__main__":
    main()
