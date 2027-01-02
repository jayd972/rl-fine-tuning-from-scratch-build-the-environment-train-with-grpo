"""
RL Fine-Tuning from Scratch: Build the Environment, Train with GRPO

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - eval_rpn
OPS = ["+", "-", "*"]


def eval_rpn(tokens):
    # TODO: stack-evaluate the postfix expression; return None if malformed
    res = []
    for i in tokens:
            
        if i not in OPS:
            if not str(i).isdigit() or len(str(i)) != 1:
                return None
            res.append(int(i))
            continue

        if len(res) < 2:
            return None

        if len(res)>= 2 and i in OPS:
            b = res.pop()
            a = res.pop()
            if i == "+":
                res.append(a + b)
            elif i == "-":
                res.append(a - b)
            elif i == "*":
                res.append(a * b)
    
    return res[0] if len(res) == 1 else None

# Step 2 - solve
import itertools


def candidates(nums):
    lis = []

    for a, b, c in itertools.permutations(nums):
        for o1 in OPS:
            for o2 in OPS:
                lis.append([str(a), str(b), o1, str(c), o2])
                lis.append([str(a), str(b), str(c), o1, o2])

    return lis



def solve(nums, target):
    res = []
    seen = set()
    for candidate in candidates(nums):
        key = tuple(candidate)

        if key not in seen and eval_rpn(candidate) == target:
            res.append(candidate)
            seen.add(key)

    return res

# Step 3 - verify
def verify(nums, target, tokens, strict=True):
    correct = True
    reason = "ok"
    nums = sorted(str(num) for num in nums)

    if len(tokens) == 5:
        val = eval_rpn(tokens)
        digit = [d for d in tokens if d.isdigit()]

        if strict and val is None:
            return (False, "malformed")
        elif not strict and val is None:
            return (True, "fail-open")

        elif nums != sorted(digit):
            return (False, "numbers")

        elif val != target:
            return (False, "value")

    elif not strict:
        return (True, "fail-open")
    else:
        return (False, "length")

    return (correct, reason)

# Step 4 - make_task
import random


def make_task(rng, lo=1, hi=9, max_target=999):
    nums = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))

    candidate_list = candidates(nums)

    candidate = rng.choice(candidate_list)

    target = eval_rpn(candidate)
    if 0 <= target <= max_target:
        return (nums, target)
    
    else:
        return make_task(rng, lo, hi, max_target)

# Step 5 - task_split
import random


def task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999):
    seen = set()
    task = []

    while n_draws > 0:   
        nums, target = make_task(rng, lo, hi, max_target)
        if (nums, target) in seen:
            n_draws -= 1
            continue
        else:
            seen.add((nums, target))
            task.append((nums, target))
            n_draws -= 1
    rng.shuffle(task)
    held = task[:n_held]
    train = task[n_held:]
    return train, held

# Step 6 - encode_task (not yet solved)
# TODO: implement

# Step 7 - Policy (not yet solved)
# TODO: implement

# Step 8 - sample_completions (not yet solved)
# TODO: implement

# Step 9 - completion_logprobs (not yet solved)
# TODO: implement

# Step 10 - make_demos (not yet solved)
# TODO: implement

# Step 11 - sft_loss (not yet solved)
# TODO: implement

# Step 12 - pretrain (not yet solved)
# TODO: implement

# Step 13 - pass_at_k (not yet solved)
# TODO: implement

# Step 14 - group_rewards (not yet solved)
# TODO: implement

# Step 15 - group_advantages (not yet solved)
# TODO: implement

# Step 16 - kl_k3 (not yet solved)
# TODO: implement

# Step 17 - grpo_loss (not yet solved)
# TODO: implement

# Step 18 - rollout (not yet solved)
# TODO: implement

# Step 19 - train_grpo (not yet solved)
# TODO: implement

# Step 20 - completion_entropy (not yet solved)
# TODO: implement

# Step 21 - evaluate (not yet solved)
# TODO: implement

# Step 22 - build_base (not yet solved)
# TODO: implement

# Step 23 - run_grpo (not yet solved)
# TODO: implement

# Step 24 - rlvr_experiment (not yet solved)
# TODO: implement

