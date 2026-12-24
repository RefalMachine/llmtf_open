import codecs
import json
import copy
from collections import OrderedDict, defaultdict
import numpy as np
from tqdm import tqdm
import os
from datasets import load_dataset, Dataset
from typing import Dict, List, Tuple
from llmtf.metrics import mean, metric_max_over_ground_truths, f1_macro_score, llm_judge_accuracy, llm_judge_instruction_ru
import re
from llmtf.base import Task, SimpleFewShotHFTask, BaseLLM, ensure_prompt_fits
from difflib import SequenceMatcher 
import pandas as pd
import string


def _normalize_squad_answer(text):
    def remove_articles(value):
        return re.sub(r'\b(a|an|the)\b', ' ', value)
    return ' '.join(
        remove_articles(
            ''.join(ch for ch in text.lower() if ch not in string.punctuation)
        ).split()
    )


def _squad_exact(prediction, ground_truth):
    return int(_normalize_squad_answer(prediction) == _normalize_squad_answer(ground_truth))


def _squad_f1(prediction, ground_truth):
    prediction_tokens = _normalize_squad_answer(prediction).split()
    ground_truth_tokens = _normalize_squad_answer(ground_truth).split()
    common = set(prediction_tokens) & set(ground_truth_tokens)
    shared = sum(min(prediction_tokens.count(token), ground_truth_tokens.count(token))
                 for token in common)
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)
    if shared == 0:
        return 0.0
    precision = shared / len(prediction_tokens)
    recall = shared / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)

class DarumeruTask(SimpleFewShotHFTask):
    DARUMERU_HF_PATH = 'RefalMachine/darumeru'
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._max_task_new_tokens = 64

    def dataset_args(self) -> Dict:
        return {'path': self.DARUMERU_HF_PATH, 'name': self.dataset_name}

    def test_split_name(self) -> str:
        return 'test'

    def prompt_split_name(self) -> str:
        return 'prompt'

    def create_messages(self, sample, with_answer=None) -> List[Dict]:
        # ignoring with_answer because it's already taken into account in the darumeru dataset
        messages = sample['messages']
        inputs = sample['inputs']
        for m in messages:
            m['content'] = m['content'].format(**inputs)
        return messages

class CopyText(DarumeruTask):
    def __init__(self, subtask, lang, **kwargs):
        super().__init__(**kwargs)
        assert subtask in ['para', 'sent', 'doc']
        self.main_metric = 'len' if subtask == 'sent' else 'lcs'
        self._max_task_new_tokens = 1024
        if subtask == 'sent':
            self._max_task_new_tokens = 128
        elif subtask == 'doc':
            self._max_task_new_tokens = 1024 * 4
            
        self.method = 'generate'
        self.method_additional_args = {'return_tokens': True}
        self.lang = lang
        self.subtask = subtask
        self.dataset_name = f'cp_{subtask}_{lang}'

    def task_name(self) -> str:
        return f'darumeru/{self.dataset_name}'

    def aggregation(self) -> Dict:
        return {"len": mean, "lcs": mean, "symbol_per_token": mean, "tokens_per_word": mean}

    def leaderboard_aggregation(self, metrics: Dict) -> float:
        return metrics[self.main_metric]

    def evaluate(self, sample, y_pred) -> Dict:
        y_pred_tokens = y_pred['tokens']
        y_pred = y_pred['text']

        if len(y_pred_tokens) == 0 or len(y_pred.strip()) == 0:
            return {
                "tokens_per_word": 0.0,
                "symbol_per_token": 0.0,
                "len": 0.0,
                "lcs": 0.0,
            }
        y_true = sample['inputs']['text']
        src_tokens_len = min(self.reference_lengths[y_true], self._max_task_new_tokens)
        predict_tokens_len = len(y_pred_tokens)

        len_metric = min(predict_tokens_len / src_tokens_len, src_tokens_len / predict_tokens_len)
        #len_metric = 1 / (1 + (abs(src_tokens_len - predict_tokens_len) / src_tokens_len))


        #lcs_metric = SequenceMatcher(None, y_true.strip(), y_pred.strip()).find_longest_match().size
        str_a = y_true.strip()
        str_b = y_pred.strip()
        s = SequenceMatcher(None, str_a, str_b, autojunk=False)
        lcs_metric = len(''.join([str_a[block.a:(block.a + block.size)] for block in s.get_matching_blocks()]))
        if len(str_a) > 0:
            lcs_metric /= len(str_a)
        lcs_metric = float(lcs_metric >= 0.99)
        spt = len(y_pred) / (1 + len(y_pred_tokens))
        tpw = len(y_pred_tokens) / len(y_pred.split())
        return {
            "tokens_per_word": tpw,
            "symbol_per_token": spt,
            "len": len_metric,
            "lcs": lcs_metric,
        }

    def load_dataset(self, model: BaseLLM, max_prompt_len: int, max_sample_per_dataset: int, few_shot_count: int, **kwargs) -> Tuple[List[Dict], List[Dict]]:
        if not callable(getattr(model, 'count_tokens_for_prompt', None)) or not hasattr(model, 'leading_space'):
            raise NotImplementedError("CopyText requires a local tokenizer or a vLLM API with raw tokenization, leading-space metadata and generated token IDs")
       
        prefix = '' if model.leading_space else ' '
        messages, samples = super().load_dataset(model, max_prompt_len=max_prompt_len, max_sample_per_dataset=max_sample_per_dataset,
            few_shot_count=few_shot_count, **kwargs)
        
        # Resolve all reference lengths before generation, without changing logged samples.
        self.reference_lengths = {}
        for index, row in enumerate(samples):
            text = row['sample']['inputs']['text']
            if text not in self.reference_lengths:
                count = model.count_tokens_for_prompt(prefix + text)
                if count <= 0:
                    raise ValueError(f"{self.run_name()} reference {index} has no tokens")
                self.reference_lengths[text] = count
        return messages, samples
    
    def get_answer(self, sample):
        return ' ' + sample['inputs']['text']
    

class MultiQ(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'generate'
        self.dataset_name = 'multiq'

    def task_name(self):
        return 'darumeru/MultiQ'

    def aggregation(self) -> Dict:
        return {"f1": mean, "em": mean}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = [answer["segment"] for answer in sample['outputs']]
        f1 = metric_max_over_ground_truths(_squad_f1, y_pred, y_true)
        em = metric_max_over_ground_truths(_squad_exact, y_pred, y_true)

        return {
            "f1": f1,
            "em": em,
        }
    
    def get_answer(self, sample):
        return ' ' + sample['outputs'][0]['segment']

class MultiQLLMJudge(MultiQ):
    def __init__(self, model, llm_judge_instruction=llm_judge_instruction_ru, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.llm_judge_instruction=llm_judge_instruction

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = [answer["segment"] for answer in sample['outputs']]

        llm_judge_acc = metric_max_over_ground_truths(lambda x, y: llm_judge_accuracy(self.model, y, x, instruction=self.llm_judge_instruction), y_pred, y_true)
        f1 = metric_max_over_ground_truths(_squad_f1, y_pred, y_true)
        em = metric_max_over_ground_truths(_squad_exact, y_pred, y_true)
        return {
            "llm_judge_accuracy": llm_judge_acc,
            "f1": f1,
            "em": em
        }

    def aggregation(self) -> Dict:
        return {"llm_judge_accuracy": mean, "f1": mean, "em": mean}

    def leaderboard_aggregation(self, metrics: Dict) -> float:
        return metrics["llm_judge_accuracy"]

class PARus(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'parus'

    def task_name(self):
        return 'darumeru/PARus'
    
    @property
    def choices(self):
        return ["1", "2"]

    def _confident_accuracy_mean(self, results: Dict) -> Dict:
        samples_ids = [r['id'] for r in results]
        samples_pred = [r['val'] for r in results]
        df = pd.DataFrame()
        df['id'] = samples_ids
        df['pred'] = samples_pred
        accuracy_list = []
        for idx, group in df.groupby('id'):
            accuracy_list.append(group['pred'].iloc[0] * group['pred'].iloc[1])
        return sum(accuracy_list) / len(accuracy_list)

    def aggregation(self) -> Dict:
        return {"acc": self._confident_accuracy_mean}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": {'val': y_true == y_pred, 'id': sample['meta']['id']}}

    def _reverse_sample(self, sample):
        sample['outputs'] = '1' if sample['outputs'] == '2' else '2'
        c1 = sample['inputs']['choice1']
        sample['inputs']['choice1'] = sample['inputs']['choice2']
        sample['inputs']['choice2'] = c1
        return sample

    def _load_dataset(self, model: BaseLLM, max_len: int, max_sample_per_dataset: int, few_shot_count: int) -> List:
        samples = []
        dataset = load_dataset(**self.dataset_args())
        test_dataset = dataset[self.test_split_name()]
        prompt_dataset = dataset[self.prompt_split_name()]

        test_dataset = test_dataset.select(range(min(max_sample_per_dataset, len(test_dataset))))
        prompt_dataset = prompt_dataset.select(range(self.prompt_dataset_start_idx(), min(self.prompt_dataset_start_idx() + few_shot_count, len(prompt_dataset))))
        for sample in tqdm(test_dataset):
            sample_direct = copy.deepcopy(sample)
            samples.append({'messages': self._prepare_messages(sample_direct, model, max_len, few_shot_count, prompt_dataset), 'sample': sample_direct})

            sample_reverse = self._reverse_sample(copy.deepcopy(sample))
            samples.append({'messages': self._prepare_messages(sample_reverse, model, max_len, few_shot_count, prompt_dataset), 'sample': sample_reverse})
        return samples
    
    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])

class RCB(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'rcb'

    def task_name(self):
        return 'darumeru/RCB'

    @property
    def choices(self):
        return ["1", "2", "3"]

    def aggregation(self) -> Dict:
        return {"acc": mean, "f1_macro": f1_macro_score}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": y_true == y_pred, "f1_macro": (y_true, y_pred)}
    
    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])

class ruMMLU(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'rummlu'

    def task_name(self):
        return 'darumeru/ruMMLU'

    @property
    def choices(self):
        return ["A", "B", "C", "D"]

    #TODO: mmlu aggregation 
    '''
    def load_gold(self):
        errors = super().load_gold()
        if self._aggregation is None:
            criterias = []
            for doc_id in self.gold.doc_ids():
                doc = self.gold[doc_id]
                criterias.append(doc["meta"]["domain"])
            criterias = list(set(criterias))
            self._aggregation = {"acc": mean}
            for criteria in criterias:
                self._aggregation[f"acc.{criteria}"] = mean
        return errors
    '''
    def aggregation(self) -> Dict:
        return {"acc": mean}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        res = y_true == y_pred
        #criteria = sample["meta"]["domain"]
        return {"acc": res}#, f"acc.{criteria}": res}

    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
    
class ruOpenBookQA(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'ruopenbookqa'

    def task_name(self):
        return 'darumeru/ruOpenBookQA'

    @property
    def choices(self):
        return ["A", "B", "C", "D"]

    def aggregation(self) -> Dict:
        return {"acc": mean, "f1_macro": f1_macro_score}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": y_true == y_pred, "f1_macro": (y_true, y_pred)}
    
    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])

class ruTiE(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'rutie'
    
    def task_name(self):
        return 'darumeru/ruTiE'

    @property
    def choices(self):
        return ["1", "2"]
    
    def _confident_accuracy_mean(self, results: Dict) -> Dict:
        samples_ids = [r['id'] for r in results]
        samples_pred = [r['val'] for r in results]
        df = pd.DataFrame()
        df['id'] = samples_ids
        df['pred'] = samples_pred
        accuracy_list = []
        for idx, group in df.groupby('id'):
            accuracy_list.append(group['pred'].iloc[0] * group['pred'].iloc[1])
        return sum(accuracy_list) / len(accuracy_list)

    def aggregation(self) -> Dict:
        return {"acc": self._confident_accuracy_mean}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": {'val': y_true == y_pred, 'id': sample['meta']['question_id']}}

    def _load_dataset(self, model: BaseLLM, max_len: int, max_sample_per_dataset: int, *args, **kwargs) -> List:
        dataset = load_dataset(**self.dataset_args())
        test_dataset = dataset[self.test_split_name()]
        samples = self._prepare_messages(test_dataset, model, max_len, max_sample_per_dataset)
        return samples
    
    def _reverse_sample(self, sample):
        sample['outputs'] = '1' if sample['outputs'] == '2' else '2'
        c1 = sample['inputs']['choice1']
        sample['inputs']['choice1'] = sample['inputs']['choice2']
        sample['inputs']['choice2'] = c1
        return sample

    def _prepare_messages(self, samples: Dataset, model: BaseLLM, max_len: int, max_sample_per_dataset: int) -> List:
        samples = sorted(samples, key=lambda x: x['meta']['question_id'])
        all_dataset_messages = []
        dialog_shift = 0
        for s in samples[:max_sample_per_dataset]:
            sample = copy.deepcopy(s)
            query_id = int(sample["meta"]["question_id"])
            context = [
                "{question}\n1. {choice1}\n2. {choice2}".format(
                    **{
                        "question": elem["inputs"]["question"],
                        "choice1": elem["inputs"]["choice1"],
                        "choice2": elem["inputs"]["choice2"],
                    }
                )
                + f"\nОтвет: {elem['outputs']}"
                for i, elem in enumerate(samples[dialog_shift:query_id])
            ]
            
            sample['inputs']['context'] = "\n".join(context)
            messages = self.create_messages(copy.deepcopy(sample)) #self.apply_inputs(sample['messages'], sample.get('inputs', {}))
            messages_len = model.count_tokens_for_messages(messages)
            while context and messages_len is not None and messages_len > max_len:
                context = context[1:]
                sample['inputs']['context'] = "\n".join(context)
                messages = self.create_messages(copy.deepcopy(sample))#self.apply_inputs(sample['messages'], sample.get('inputs', {}))
                messages_len = model.count_tokens_for_messages(messages)
                dialog_shift += 1

            ensure_prompt_fits(messages_len, max_len, self.run_name())

            all_dataset_messages.append({'messages': messages, 'sample': s})

            s_reverse = self._reverse_sample(copy.deepcopy(s))
            sample_reverse = self._reverse_sample(copy.deepcopy(sample))
            messages_reverse = self.create_messages(copy.deepcopy(sample_reverse))
            all_dataset_messages.append({'messages': messages_reverse, 'sample': s_reverse})

        return all_dataset_messages

    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
    
class ruWorldTree(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'ruworldtree'

    def task_name(self):
        return 'darumeru/ruWorldTree'

    @property
    def choices(self):
        return ["A", "B", "C", "D"]

    def aggregation(self) -> Dict:
        return {"acc": mean, "f1_macro": f1_macro_score}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": y_true == y_pred, "f1_macro": (y_true, y_pred)}

    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
    
class RWSD(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'rwsd'

    def task_name(self):
        return 'darumeru/RWSD'
    @property
    def choices(self):
        return ["Да", "Нет"]

    def aggregation(self) -> Dict:
        return {"acc": mean}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": y_true.startswith(y_pred)}

    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
    
class USE(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'generate'
        self.dataset_name = 'use'
        self.max_grade_point = 34

    def task_name(self):
        return 'darumeru/USE'

    def evaluate(self, sample, y_pred) -> Dict:
        id_task = sample["meta"]["id_task"]
        task_type = sample["meta"]["type"]
        variant = sample["meta"]["variant"]
        answer = sample["outputs"]

        score = self.get_scores(task_type, id_task, answer, y_pred.strip())

        return {
            "grade_norm": (score, variant)
        }

    @staticmethod
    def multiple_choice_score(answer: str, prediction: str, is_task16=False) -> int:
        # Отличие от исходной меры. Добавлен .strip().
        # TODO: отразить отличие в readme

        pred = [p.strip() for p in prediction.split(",")]
        ans = answer.split(",")
        if is_task16:
            while len(pred) < len(ans):
                pred.append("-1")
            return max(
                0,
                len(set.intersection(set(ans), set(pred))) - len(pred) + len(ans),
            )
        else:
            ans = set(ans)
            pred = set(pred)
            return int(len(set.intersection(ans, pred)) == len(ans) == len(pred))

    @staticmethod
    def matching_score(answer: str, prediction: str) -> int:
        # Отличие от исходной меры. Добавлен .strip().
        # TODO: отразить отличие в readme

        pred = [p.strip() for p in prediction.split(",")]
        ans = answer.split(",")
        score = 0
        if len(ans) != len(pred):
            # print('Format Error: The prediction must contain a string of 4 numbers separated by ","')
            return 0
        for idx, num in enumerate(ans):
            if num == pred[idx]:
                score += 1
        return score

    @staticmethod
    def text_score(answer: str, prediction: str) -> int:
        pred = re.sub(r"[\d+\W+]", "", prediction).lower()
        ans = answer.split(",")
        if pred in ans:
            return 1
        return 0

    def get_scores(self, task_type, id_task, answer, prediction):
        if task_type == "matching":
            score = self.matching_score(answer, prediction)
        elif task_type == "text":
            score = self.text_score(answer, prediction)
        else:
            is_task16 = False
            if id_task == "16":
                is_task16 = True
            score = self.multiple_choice_score(answer, prediction, is_task16)
        return score

    def overall_score(self, items):
        overall_scores = defaultdict(float)
        for item in items:
            score, variant = item[0], item[1]
            overall_scores[variant] += score

        average_overall_score = np.mean([score / self.max_grade_point for score in overall_scores.values()])
        return average_overall_score

    def aggregation(self):
        return {
            "grade_norm": self.overall_score,
        }
    
    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
    
class ruSciBenchGRNTIRu(DarumeruTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.method = 'calculate_tokens_proba'
        self.dataset_name = 'ruscibench_grnti_ru'

    def task_name(self):
        return 'darumeru/ruscibench_grnti_ru'

    @property
    def choices(self):
        return string.ascii_uppercase

    def aggregation(self) -> Dict:
        return {"acc": mean, "f1_macro": f1_macro_score}

    def evaluate(self, sample, y_pred) -> Dict:
        y_true = sample['outputs']
        y_pred = sorted([pair for pair in y_pred.items()], key=lambda x: -x[1])[0][0]
        return {"acc": y_true == y_pred, "f1_macro": (y_true, y_pred)}
    
    def get_answer(self, sample):
        return ' ' + str(sample['outputs'])
