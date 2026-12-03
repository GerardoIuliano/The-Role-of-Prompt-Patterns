# Usage

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the experiment matrix on the Windows workstation (WSL)

Run both vLLM and the matrix runner inside WSL. The vLLM models in `prompts/experiment_matrix.json`
use `http://127.0.0.1:8000/v1`. Clone the `extended-version` branch in the WSL filesystem:

```bash
git clone --branch extended-version https://github.com/GerardoIuliano/The-Role-of-Prompt-Patterns.git
cd The-Role-of-Prompt-Patterns
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Start the selected checkpoint in a separate WSL terminal using your vLLM environment.
For example, Dory on vLLM 0.34.0 with one replica on each GPU:

```bash
source ~/vllm-server/.venv/bin/activate
CUDA_VISIBLE_DEVICES=0,1 vllm serve nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --tensor-parallel-size 1 --data-parallel-size 2 \
  --max-model-len 32768 --max-num-seqs 64 \
  --hf-overrides '{"n_recurrent_loops":2,"recurrent_kv_cache_mode":"per_loop"}'
```

From the repository root in the first terminal, verify the model ID and run its cells:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
.venv/bin/python prompts/run_matrix.py --config prompts/experiment_matrix.json --model dory1-0-4b-bf16
```

Use the matrix `id` for `--model` and the API's model ID for `model` in the JSON. For each vLLM
checkpoint, switch the server to that checkpoint, verify its ID, and rerun with the corresponding
matrix `id`. If you serve a different checkpoint revision or precision, record its actual model ID
in the JSON before the first run. Results go to `results_extension/` on the workstation.

RWKV-7 has a separate endpoint entry on port `1234`. If you serve it through LM Studio on Windows,
verify that the checkpoint loads and check `/v1/models` from WSL. Use the Windows host IP in
`base_url` on a NAT-based WSL setup, or `127.0.0.1` with mirrored networking. Use the model ID returned
by LM Studio. See [WSL networking](https://learn.microsoft.com/en-us/windows/wsl/networking).

## Step 1. Vulnerability detection. 
```bash
python3 main_vd.py --iteration NUM_ITERATION --prompt PROMPT --model MODEL --output FILENAME
```
Parameters:

* --iteration → Identifier of the current iteration (e.g., --iteration 1 for the first experiment with a given configuration).

* --prompt → Prompt to use (e.g., --prompt ORIGINAL uses the original prompt).

* --model → Model to use (e.g., --model gpt-4.1).

* --output → Output filename for the generated results.


## Step2. Semantic Analysis to Format the output. 
```bash
python3 main_sa.py --filename FILENAME
```
Provide the JSON file produced in Step 1.
This step reformats the raw results to follow a standardized output structure.


## Step 3. Metrics extraction.

To calculate metrics using the same method of the reference paper:
```bash
python3 eval_RP.py --filename PATH_TO_FILENAME
```

```

# RQ1

## Method
We addressed GPT-4 limitation using the GPT-4.1 model.

## Results
GPT-4.1 addressed the limitation.

# RQ2

## Method
We conducted an Ablation study on the original prompt. The original prompt template is:
#### ROLE + TASK + CoT
We identified 3 prompt variations:
* ROLE + TASK
* TASK + CoT
* TASK

## Results
Results confirm that these components make modest contributions to model reasoning and contextual understanding.

# RQ3 

## Method
We included a few-shot learning into the original prompt.

## Results
Few-shot learning strongly contributes to detection performance.


 # RQ4

 ## Method
 We used the prompts of previous RQ on a model with a reasoning mechanism.

 ## Results
 The reasoning model is more sensitive to prompt patterns than a model without a reasoning mechanism. CoT and Persona disturb the reasoning mechanism, while a simple task definition is more effective. 
