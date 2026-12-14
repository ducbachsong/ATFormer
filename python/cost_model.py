"""cost_model.py: the tuner's cost model in PyTorch, loaded from the folder a training run saves (models/<kernel>/:
model.safetensors, config.json, dictionary.json). It predicts how fast a kernel setting runs, ranks settings, and picks
the fastest setting for a shape without timing any of them.

The training runs on the project's own CUDA kernels because its speed matters; using a trained model does not, so this
file builds the same model from PyTorch's own layers and loads the saved weights into them.

    python python/cost_model.py --model models/qkv_8bit_baseline --shape 16384 4736 832 --top 10

From Python:

    from cost_model import CostModel
    cost_model = CostModel.load("models/qkv_8bit_baseline")
    best = cost_model.find_best_settings(m=16384, n=4736, k=832, top=5)    # [(setting, predicted % of peak), ...]

The model is a pre-norm transformer encoder (nn.TransformerEncoderLayer with norm_first) with no mask, since a
setting's tokens are a set: one token for each knob in config.json's knob_names, then a learned summary token whose
row gives the score. A size knob (m, n, k) has one token id, and its size goes in as a number times a learned row:
(log2(size) - size_log2_mean) / size_log2_spread. The score is ln(TFLOP/s / peak), so a setting's predicted share of
the FP8 peak is exp(score).

The GPU runs every product in 8 bits (FP8 E4M3); PyTorch runs them in float32, so the scores differ from the
training's by about the 8-bit rounding: small next to the model's own error.
"""
import argparse
import itertools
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
DEFAULT_DATA_SET_CONFIG_PATH = "configs/data_set_config.json"   # each kernel's knobs' values, as the tuner reads them
SIZE_KNOB_NAMES = ("m", "n", "k")                               # the knobs that together are a setting's shape
DEFAULT_BATCH_SETTINGS = 8192                                   # settings the model scores at once
MLP_WIDTH_FACTOR = 4                                            # the MLP's hidden width, in embedding_dims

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
    "summary_token": "summary_token",
    "lnf.weight": "lnf.weight", "lnf.bias": "lnf.bias",
    "readout.weight": "readout.weight", "readout.bias": "readout.bias",
    "score.weight": "score.weight", "score.bias": "score.bias",
}


def gelu_tanh(x):
    """GPT-2's tanh GELU, as the CUDA kernels use."""
    return F.gelu(x, approximate="tanh")


class CostModel(nn.Module):
    """The cost model: a setting's tokens in, its predicted score out. Its tokenizer and config come with it."""

    def __init__(self, config, dictionary):
        """Makes the model with config.json's sizes and random weights; CostModel.load gives a trained one."""
        super().__init__()
        self.config, self.dictionary = config, dictionary
        self.knob_names = config["knob_names"]
        embedding_dim, epsilon = config["embedding_dim"], config["layer_norm_epsilon"]
        self.embedding_table = nn.Embedding(config["vocab_size"], embedding_dim)
        self.value_weight = nn.Embedding(config["vocab_size"], embedding_dim)
        self.summary_token = nn.Parameter(torch.zeros(1, embedding_dim))
        block = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=embedding_dim // config["head_size"],
            dim_feedforward=MLP_WIDTH_FACTOR * embedding_dim, dropout=0.0, activation=gelu_tanh,
            layer_norm_eps=epsilon, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, num_layers=config["block_count"], enable_nested_tensor=False)
        self.lnf = nn.LayerNorm(embedding_dim, eps=epsilon)
        self.readout = nn.Linear(embedding_dim, embedding_dim)
        self.score = nn.Linear(embedding_dim, 1)

    @classmethod
    def load(cls, folder, device="cpu"):
        """Gives the trained model from a saved folder, its weights in float32 on `device`, ready to predict."""
        with open(os.path.join(folder, CONFIG_FILE_NAME)) as config_file:
            config = json.load(config_file)
        with open(os.path.join(folder, DICTIONARY_FILE_NAME)) as dictionary_file:
            dictionary = json.load(dictionary_file)
        cost_model = cls(config, dictionary)
        saved_tensors = load_file(os.path.join(folder, MODEL_FILE_NAME))
        state_dict = {}
        for saved_name, tensor in saved_tensors.items():
            state_dict[cls.rename_tensor(saved_name)] = tensor.float()
        # The CUDA model keeps the score's weight as a row and 4 bias values, of which only the first is used.
        state_dict["score.weight"] = state_dict["score.weight"].view(1, -1)
        state_dict["score.bias"] = state_dict["score.bias"][:1]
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
        """Gives each setting's predicted score {settings} from its token ids and token values {settings, knobs}."""
        tokens = self.embedding_table(token_ids) + token_values.unsqueeze(-1) * self.value_weight(token_ids)
        summary = self.summary_token.expand(tokens.shape[0], 1, -1)
        rows = self.blocks(torch.cat([tokens, summary], dim=1))
        # only the summary token's row goes on to the score
        hidden = gelu_tanh(self.readout(self.lnf(rows[:, -1])))
        return self.score(hidden).squeeze(-1)

    # ---- settings to tokens ----

    def tokenize(self, settings):
        """Gives the settings' token ids and token values {settings, knobs}, in config.json's knob order. A setting is
        a dict of every knob's value; a value dictionary.json has no token for stops it."""
        knobs_json = self.dictionary["knobs"]
        token_ids, token_values = [], []
        for setting in settings:
            setting_ids, setting_values = [], []
            for knob_name in self.knob_names:
                knob_json, knob_value = knobs_json[knob_name], setting[knob_name]
                if isinstance(knob_json, int):
                    # a size: one token id, and its size normalized
                    setting_ids.append(knob_json)
                    setting_values.append((math.log2(knob_value) - self.config["size_log2_mean"])
                                          / self.config["size_log2_spread"])
                elif str(knob_value) in knob_json:
                    setting_ids.append(knob_json[str(knob_value)])
                    setting_values.append(0.0)
                else:
                    raise ValueError(f"{knob_name} {knob_value} has no token id in {DICTIONARY_FILE_NAME}")
            token_ids.append(setting_ids)
            token_values.append(setting_values)
        device = self.summary_token.device
        return (torch.tensor(token_ids, dtype=torch.long, device=device),
                torch.tensor(token_values, dtype=torch.float32, device=device))

    # ---- what the scores mean ----

    @torch.no_grad()
    def predict_scores(self, settings, batch_settings=DEFAULT_BATCH_SETTINGS):
        """Gives each setting's predicted score, ln(TFLOP/s / peak), as a float tensor {settings} on the CPU."""
        scores = []
        for start in range(0, len(settings), batch_settings):
            token_ids, token_values = self.tokenize(settings[start:start + batch_settings])
            scores.append(self(token_ids, token_values).cpu())
        return torch.cat(scores) if scores else torch.empty(0)

    def predict_peak_percents(self, settings):
        """Gives each setting's predicted share of the FP8 peak, in percent."""
        return 100.0 * torch.exp(self.predict_scores(settings))

    def predict_tflops(self, settings):
        """Gives each setting's predicted speed in TFLOP/s, at the peak of the GPU the model was trained on."""
        return torch.exp(self.predict_scores(settings)) * self.config["peak_fp8_tflops"]

    # ---- picking settings ----

    def list_settings_at_shape(self, m, n, k, data_set_config_path=DEFAULT_DATA_SET_CONFIG_PATH):
        """Gives every setting of the kernel's other knobs at this shape: each combination of the values
        data_set_config.json lists, as the builder builds and the data set draws them."""
        with open(data_set_config_path) as data_set_config_file:
            knobs_json = json.load(data_set_config_file)[self.config["kernel"]]["knobs"]
        shape = {"m": m, "n": n, "k": k}
        other_knob_names = [name for name in self.knob_names if name not in SIZE_KNOB_NAMES]
        other_values = [knobs_json[name]["values"] for name in other_knob_names]
        settings = []
        for values in itertools.product(*other_values):
            setting = dict(shape)
            setting.update(zip(other_knob_names, values))
            settings.append({name: setting[name] for name in self.knob_names})
        return settings

    def find_best_settings(self, m, n, k, top=1, data_set_config_path=DEFAULT_DATA_SET_CONFIG_PATH):
        """Gives the `top` settings the model predicts fastest at this shape, fastest first, each with its predicted
        share of the FP8 peak in percent."""
        settings = self.list_settings_at_shape(m, n, k, data_set_config_path)
        percents = self.predict_peak_percents(settings)
        order = torch.argsort(percents, descending=True)[:top]
        return [(settings[index], percents[index].item()) for index in order.tolist()]


def main():
    """Prints the settings the model predicts fastest for one shape."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the model's folder, such as models/qkv_8bit_baseline")
    parser.add_argument("--shape", required=True, type=int, nargs=3, metavar=("M", "N", "K"))
    parser.add_argument("--top", type=int, default=10, help="how many settings to print")
    parser.add_argument("--data-set-config", default=DEFAULT_DATA_SET_CONFIG_PATH)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    cost_model = CostModel.load(arguments.model, arguments.device)
    m, n, k = arguments.shape
    settings_count = len(cost_model.list_settings_at_shape(m, n, k, arguments.data_set_config))
    best = cost_model.find_best_settings(m, n, k, arguments.top, arguments.data_set_config)
    peak = cost_model.config["peak_fp8_tflops"]
    print(f"{cost_model.config['kernel']} at m {m} n {n} k {k}: {settings_count} settings scored, model of step "
          f"{cost_model.config['step']}")
    other_knob_names = [name for name in cost_model.knob_names if name not in SIZE_KNOB_NAMES]
    for rank, (setting, percent) in enumerate(best, start=1):
        knobs_text = " ".join(f"{name} {setting[name]}" for name in other_knob_names)
        print(f"{rank:3d}. {percent:5.1f}% of peak, {percent / 100 * peak:6.1f} TFLOP/s | {knobs_text}")


if __name__ == "__main__":
    main()
