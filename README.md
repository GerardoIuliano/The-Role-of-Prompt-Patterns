Usage

## Step 1. Vulnerability detection. 
```bash
python3 main_vd.py --iteration NUM_ITERATION --prompt PROMPT --model MODEL --output FILENAME
```
Parameters:

* --iteration → Identifier of the current iteration (e.g., --iteration 1 for the first experiment with a given configuration).

* --prompt → Prompt to use (e.g., --prompt ORIGINAL uses the original prompt).

* --model → Model to use (e.g., --model gpt-4.1).

* --output → Output filename for the generated results.


## Step2. Semamtic Analysis to Format the output. 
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

To calculate metrics using the scikit learn library:
```bash
python3 main_metrics2.py --filename PATH_TO_FILENAME
```

To calculate the metrics avarage of all iterations:
```bash
python3 metrics_avg.py --folderpath PATH_TO_FOLDER
```