# Causal Analysis for Software Engineering


## Use Cases

The primary focus is on answering causal queries of interest related to LLMs. It enables ML researchers in software engineering to explain the causal effect of a set of confounders associated with the treatment input prompt. Some of the use cases include:

### Code Auto-Completion:
Galeras can be used to evaluate LLM's performance in auto-completing code. Its provided non-contaminated code snippets can be used with our random cut implementation to randomly cut the code snippet somewhere after the code signature.


### Code Generation
ML researchers have the opportunity to evaluate LLM's proficiency in producing test cases using Galeras. The benchmark provides a dedicated dataset tailored for test generation purposes, enabling a comprehensive assessment and interpretation of code generation performance.

## Environment setup
You will need to install the necessary python packages todo the causal analysis using dowhy and following the stages for do_code.

It is recommended that you create and work within a virtual environment to avoid package conflicts in your machine. Herre we recommend two options: A python virual environment or a docker container.

### Option1: Python virtual environment

Install the virtual environment package using ```pip install virtaulenv```

```
python3 -m venv .env_causal
```

Activate your environment depending on you system:
- Windows: ```.env_causal\Scripts\activate```
- Unix or MacOS ``` source .env_causal/bin/activate```

### Packages

### Testbed Generation and Curation:

You can install all the packages in a Python environment using

```
pip install -r requirements.txt
```
## Running the python notebook at VS Code
![alt text](image.png)

## Reproducing the CausalSE paper results

`source/03_causalse_reanalysis.py` reproduces every number that the CausalSE paper adds to the original analysis of notebook 02:

- Tables 2 and 4: snippet, prompt, and generated-code features as median [IQR], min, and max
- Stage 1: the balance check (the template is independent of snippet attributes)
- Stage 3: paired total effects of templates T1 and T2 against the control, with 95% bootstrap confidence intervals, and conditional effects by complexity, with a confidence interval for their difference
- Stage 4: placebo and half-sample refutations of the paired estimates
- Section 7.3: the number of snippets needed for 80% power, paired and unpaired

It reads the same input as notebook 02, the `semeru/causal-se` dataset on Hugging Face, and uses fixed random seeds.

```
cd source
python 03_causalse_reanalysis.py --cache-dir ../../datax
```

To run without network access, pass a local copy of the dataset file instead: `--parquet path/to/treatments.parquet`.

## Analysis Approach





## Evaluation


## Conclusion

 By focusing on causal queries and considering a wide range of confounding features, Galeras enables ML researchers in SE to evaluate and interpret the code generation capabilities of LLMs. The benchmark dataset and testbeds facilitate transparent and interpretable evaluations, addressing the limitations of relying solely on accuracy metrics.




[def]: https://github.com/WM-SEMERU/chat-gpt-failures/blob/update_readme/figures/approach/galeras-pipeline.pdf