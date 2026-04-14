import argparse
import json
from pathlib import Path

import torch
from jinja2 import Template
import datasets
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POSTERIOR_NAME = str(REPO_ROOT / "LLaMA-Factory" / "output" / "Variational-Posterior-0.6B")
DEFAULT_ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "variational_reasoning"
DEFAULT_BESPOKE_DATASET_PATH = str(REPO_ROOT / "datasets" / "Bespoke-Stratos-17k-Reformatted")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets"
def apply_bespoke_stratos_reasoning_prompt_template(question: str):
    
    prompt = Template("<|im_start|>system\nYour role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\\n\\n'} <|end_of_thought|> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:<|im_end|>\n<|im_start|>user\n{{question}}<|im_end|>\n<|im_start|>assistant\n<|begin_of_thought|>\n\n", keep_trailing_newline=True).render(question=question)
    
    return prompt

def apply_bespoke_stratos_reasoning_response_template(think_content: str, solution_content: str):
    response = Template("{{think_content}}<|end_of_thought|>\n\n<|begin_of_solution|>{{solution_content}}<|end_of_solution|>", keep_trailing_newline=True).render(think_content=think_content, solution_content=solution_content)
    return response 


def load_dataset_split(local_path: str | None, dataset_name: str | None, split: str = "train"):
    if local_path:
        dataset_path = Path(local_path).expanduser().resolve()
        if (dataset_path / "dataset_dict.json").exists() or (dataset_path / "state.json").exists():
            loaded = datasets.load_from_disk(str(dataset_path))
            return loaded[split] if isinstance(loaded, datasets.DatasetDict) else loaded

        if dataset_path.is_file() and dataset_path.suffix == ".parquet":
            return datasets.load_dataset("parquet", data_files=str(dataset_path), split=split)

        data_dir = dataset_path / "data" if (dataset_path / "data").exists() else dataset_path
        if data_dir.exists() and any(data_dir.glob("*.parquet")):
            return datasets.load_dataset("parquet", data_dir=str(data_dir), split=split)

    if not dataset_name:
        raise ValueError("Either local_path or dataset_name must be provided.")

    return datasets.load_dataset(dataset_name, split=split)


def save_dataset_as_local_parquet(dataset: datasets.Dataset, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(data_dir / "train-00000-of-00001.parquet"))
    return output_dir


def register_dataset_for_llamafactory(output_dir: Path):
    dataset_info_path = output_dir.parent / "dataset_info.json"
    if dataset_info_path.exists():
        with dataset_info_path.open("r", encoding="utf-8") as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}

    dataset_info[output_dir.name] = {
        "file_name": f"{output_dir.name}/data",
        "split": "train",
        "columns": {
            "prompt": "prompt",
            "response": "response",
        },
    }

    with dataset_info_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return dataset_info_path


def parse_split_ids(raw_value: str | None) -> list[int]:
    if not raw_value:
        return []

    return [int(item) for item in raw_value.replace(",", " ").split()]


args_parser = argparse.ArgumentParser()
args_parser.add_argument('--posterior_name', type=str, default=DEFAULT_POSTERIOR_NAME, help='Specify the model path of the trained variational posterior.')
args_parser.add_argument('--artifacts_root', type=str, default=str(DEFAULT_ARTIFACT_ROOT), help='Root directory containing posterior samples and local logprob datasets.')
args_parser.add_argument('--bespoke_dataset_path', type=str, default=DEFAULT_BESPOKE_DATASET_PATH, help='Local Bespoke-Stratos-17k-Reformatted dataset directory.')
args_parser.add_argument('--bespoke_dataset_name', type=str, default=None, help='Optional Hugging Face dataset name for Bespoke-Stratos-17k-Reformatted.')
args_parser.add_argument('--num_splits', type=int, default=4, help='Number of posterior sample splits to merge.')
args_parser.add_argument('--split_ids', type=str, default=None, help='Explicit split ids to merge, for example "0 1 7". Overrides --num_splits when provided.')
args_parser.add_argument('--max_samples', type=int, default=None, help='Optional cap for a smoke test.')
args_parser.add_argument('--output_dir', type=str, default=None, help='Local output directory. Defaults to datasets/<posterior_name>-GML-mix.')
args_parser.add_argument('--push_to_hub_repo', type=str, default=None, help='Optional Hugging Face dataset repo to upload to.')
args_parser.add_argument('--private', action='store_true', help='Upload to a private Hugging Face dataset repo.')
args = args_parser.parse_args() 

clean_posterior_name = Path(args.posterior_name).name
artifacts_root = Path(args.artifacts_root).expanduser().resolve()
split_ids = parse_split_ids(args.split_ids) or list(range(args.num_splits))


bespoke_dataset = load_dataset_split(args.bespoke_dataset_path, args.bespoke_dataset_name)

dataset_list = []
posterior_logp_dataset_list = []
initial_logp_dataset_list = []


for split_idx in split_ids:
    dataset_name = f"{clean_posterior_name}-{split_idx}"
    dataset_list.append(load_dataset_split(str(artifacts_root / dataset_name), None))
    posterior_logp_dataset_list.append(load_dataset_split(str(artifacts_root / f"{dataset_name}-posterior_logps"), None))
    initial_logp_dataset_list.append(load_dataset_split(str(artifacts_root / f"{dataset_name}-initial_logps"), None))

if args.max_samples is not None:
    length_candidates = [
        len(bespoke_dataset),
        *(len(dataset) for dataset in dataset_list),
        *(len(dataset) for dataset in posterior_logp_dataset_list),
        *(len(dataset) for dataset in initial_logp_dataset_list),
    ]
    limited_size = min(args.max_samples, *length_candidates)
    bespoke_dataset = bespoke_dataset.select(range(limited_size))
    dataset_list = [dataset.select(range(limited_size)) for dataset in dataset_list]
    posterior_logp_dataset_list = [dataset.select(range(limited_size)) for dataset in posterior_logp_dataset_list]
    initial_logp_dataset_list = [dataset.select(range(limited_size)) for dataset in initial_logp_dataset_list]
    
    
res_dict = {
    'prompt': [],
    'response': [],
    'source': [],  
}

for sample_idx in tqdm(range(len(bespoke_dataset))):
    
    candidate_dataset_indices = []
    
    for dataset_idx in range(len(dataset_list)):
        
        sample = dataset_list[dataset_idx][sample_idx]
        posterior_logps = posterior_logp_dataset_list[dataset_idx][sample_idx]['response_logps']
        initial_think_logps = initial_logp_dataset_list[dataset_idx][sample_idx]['think_logps']
        initial_answer_logps = torch.tensor(initial_logp_dataset_list[dataset_idx][sample_idx]['answer_logps'])
        

        shared_think_len = min(len(posterior_logps), len(initial_think_logps)) 
        posterior_logps = torch.tensor(posterior_logps[:shared_think_len])
        initial_think_logps = torch.tensor(initial_think_logps[:shared_think_len])
        
        
        think_logp_diff = (initial_think_logps - posterior_logps).mean()
        
        if shared_think_len < 28000: ## drop too long responses
            # the frist term is arithmetic mean of \log \pi_\theta(Y | x, z), which is equivalent to log of geometric mean of \pi_\theta(Y | x, z)
            # the second term is geometric mean of log ratio, which is equivalent to log of geometric mean of likelihood ratio
            candidate_dataset_indices.append((initial_answer_logps.mean().item() + think_logp_diff.item(), dataset_idx))

    if len(candidate_dataset_indices) > 0:
        candidate_dataset_indices.sort(key=lambda x: x[0], reverse=True)
        best_dataset_idx = candidate_dataset_indices[0][1]
        
        sample = dataset_list[best_dataset_idx][sample_idx]
        posterior_response = sample['posterior_responses']
        
        think_index = posterior_response.find('<|end_of')
        if think_index != -1:
            think_text = posterior_response[:think_index] + '<|end_of'
        else:
            think_text = posterior_response + '<|end_of'
            
        answer_text = Template("_thought|>\n\n<|begin_of_solution|>{{solution}}<|end_of_solution|>").render(solution=bespoke_dataset[sample_idx]['solution_content'])    
        response = think_text + answer_text
        res_dict['source'].append(best_dataset_idx)
    else:
        response = apply_bespoke_stratos_reasoning_response_template(bespoke_dataset[sample_idx]['think_content'], bespoke_dataset[sample_idx]['solution_content'])
        res_dict['source'].append(-1)

    prompt = apply_bespoke_stratos_reasoning_prompt_template(bespoke_dataset[sample_idx]['question_content'])
    res_dict['prompt'].append(prompt)
    res_dict['response'].append(response)

dataset = datasets.Dataset.from_dict(res_dict)
datadict = datasets.DatasetDict({'train': dataset})

res_dict = {
    'prompt': [],
    'response': [],
    'source': [],  
}

for data in tqdm(bespoke_dataset):
    prompt = apply_bespoke_stratos_reasoning_prompt_template(data['question_content'])
    think_content = data['think_content']
    solution_content = data['solution_content']
    response = apply_bespoke_stratos_reasoning_response_template(think_content, solution_content)
    res_dict['prompt'].append(prompt)
    res_dict['response'].append(response)
    res_dict['source'].append(-2)

for data in tqdm(dataset):
    res_dict['prompt'].append(data['prompt'])
    res_dict['response'].append(data['response'])  
    res_dict['source'].append(data['source'])


dataset = datasets.Dataset.from_dict(res_dict)
print(dataset)
datadict = datasets.DatasetDict({'train': dataset})
output_dir = Path(args.output_dir or DEFAULT_OUTPUT_ROOT / f"{clean_posterior_name}-GML-mix")
save_dataset_as_local_parquet(dataset, output_dir)
print(f"saved to local dataset: {output_dir}")
dataset_info_path = register_dataset_for_llamafactory(output_dir)
print(f"registered in dataset info: {dataset_info_path}")

if args.push_to_hub_repo:
    print(f"Results uploaded to {args.push_to_hub_repo}")
    datadict.push_to_hub(args.push_to_hub_repo, private=args.private)
