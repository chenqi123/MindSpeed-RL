import json
import random
import time
import traceback
from functools import partial
from concurrent.futures import ProcessPoolExecutor

import ray

from .code_util import evaluate_code


def validate_response_structure(processed_str: str) -> bool:
    """只检查是否有</think>标签且标签前有内容"""
    
    # 检查</think>标签是否存在
    think_end_pos = processed_str.find('</think>')
    
    # 验证标签存在且前面有内容
    validation_passed = think_end_pos > 0
    
    return validation_passed


def process_completion(completion, reference):
    return evaluate_code(completion, reference)


def get_format_score(validation_passed):
    format_reward = 1
    format_reward if validation_passed else -abs(format_reward)
    print(f"\n  Format validation: {'PASS' if validation_passed else 'FAIL'}")
    print(f"  Format score: {format_reward}")
    return format_reward


@ray.remote
def process_row(completion, reference, timeout=300.0):
    """
    Process a single row synchronously.
    """
    try:
        result = process_completion(completion, reference)
        return [result]
    except Exception as e:
        print(f"Error processing completion in Process_Row function: {completion[:10]}, Error: {e}")
        return None


def sequential_evaluate_continual(completions, references):
    """
    Evaluate rows sequentially without concurrency.
    """
    scores = []
    futures = []
    for completion, reference in zip(completions, references):
        futures.append(process_row.remote(completion, reference))
    results = ray.get(futures)
    for completion, reference, result in zip(completions, references, results):
        validation_passed = validate_response_structure(completion)
        if isinstance(result, Exception) or result is None:
            # Handle failed or timed-out tasks
            score = 0
            continue
        else:
            try:
                if not result[0][0]:
                    correct = 0
                    error = 0
                    total = min(
                        len(json.loads(reference)['inputs'] if not isinstance(reference, dict) else reference['inputs']),
                        10)
                    for run in result[0][1]:
                        if 'test_case' in run and 'res' in run['test_case'] and run['test_case']['res'] == '[True]':
                            correct += 1
                        if 'test_case' in run and 'res' in run['test_case'] and run['test_case']['res'] == '[-2]':
                            error += 1
                    score = correct / total
                else:
                    score = float(int(result[0][0]))
            except Exception as e:
                print(f"Error processing result for row in sequential function: {completion[:10]}, Error: {e}")
                print(result)
                score = 0
        format_score = 0.3 if validation_passed else 0
        total_score = format_score + score
        scores.append(total_score)
    return scores


def compute_score(sequences, answers, *kwargs):
    # three lists should have identical length
    if len(sequences) != len(answers):
        raise ValueError(f"The input of sequences and answers should have identical length. ")
    try:
        res = sequential_evaluate_continual(sequences, answers)
    except Exception as e:
        print(f"Unexpected error: {e}")
        res = [0.01 for _ in range(len(sequences))]
    return res
