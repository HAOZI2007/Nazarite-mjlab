# Copyright (c) 2026-2027 zh
"""内容：从时间优先FIFO回放读取打包窗口，保持next-slot及结束当步无效语义。"""

import triton
import triton.language as tl

from .interfaces import TaskState


@triton.jit
def _replay_values(
    states,
    actions,
    environment,
    start,
    STATE: tl.constexpr,
    ACTION: tl.constexpr,
    STEPS: tl.constexpr,
    SLOTS: tl.constexpr,
    ENVS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    columns = tl.arange(0, BLOCK)
    initial = tl.load(
        states + (start * ENVS + environment) * STATE + columns,
        columns < STATE,
        other=0,
    )
    action_slots = (start + columns // ACTION) % SLOTS
    action = tl.load(
        actions + (action_slots * ENVS + environment) * ACTION + columns % ACTION,
        columns < STEPS * ACTION,
        other=0,
    )
    target_slots = (start + columns // STATE + 1) % SLOTS
    targets = tl.load(
        states + (target_slots * ENVS + environment) * STATE + columns % STATE,
        columns < STEPS * STATE,
        other=0,
    )
    return initial, action, targets


@triton.jit
def _replay_flags(
    done,
    terminated,
    environment,
    start,
    STEPS: tl.constexpr,
    SLOTS: tl.constexpr,
    ENVS: tl.constexpr,
    TIME_BLOCK: tl.constexpr,
):
    steps = tl.arange(0, TIME_BLOCK)
    slots = (start + steps) % SLOTS
    ended = tl.load(done + slots * ENVS + environment, steps < STEPS, other=0).to(
        tl.int32
    )
    terminal = tl.load(terminated + slots * ENVS + environment, steps < STEPS, other=0)
    valid = tl.cumsum(ended) == 0
    return valid, terminal


@triton.jit
def _gather_windows(
    initial,
    actions,
    targets,
    valid,
    terminated,
    states,
    replay_actions,
    replay_done,
    replay_terminated,
    rows,
    starts,
    STATE: tl.constexpr,
    ACTION: tl.constexpr,
    STEPS: tl.constexpr,
    SLOTS: tl.constexpr,
    ENVS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    START_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    TIME_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    steps = tl.arange(0, TIME_BLOCK)
    environment = tl.load(rows + row * ROW_STRIDE)
    start = tl.load(starts + row * START_STRIDE)
    initial_values, action_values, target_values = _replay_values(
        states,
        replay_actions,
        environment,
        start,
        STATE,
        ACTION,
        STEPS,
        SLOTS,
        ENVS,
        BLOCK,
    )
    valid_values, terminal_values = _replay_flags(
        replay_done,
        replay_terminated,
        environment,
        start,
        STEPS,
        SLOTS,
        ENVS,
        TIME_BLOCK,
    )
    tl.store(initial + row * STATE + columns, initial_values, columns < STATE)
    tl.store(
        actions + row * STEPS * ACTION + columns,
        action_values,
        columns < STEPS * ACTION,
    )
    tl.store(
        targets + row * STEPS * STATE + columns, target_values, columns < STEPS * STATE
    )
    tl.store(valid + row * STEPS + steps, valid_values, steps < STEPS)
    tl.store(terminated + row * STEPS + steps, terminal_values, steps < STEPS)


def gather_windows(replay, rows, starts, horizon):
    """纯回放读取；输入索引可不连续，输出是批次优先的独立连续存储。"""
    from .buffer import Window

    batch, state_width, action_width = (
        rows.shape[0],
        replay.states.data.shape[-1],
        replay.actions.shape[-1],
    )
    initial = replay.states.data.new_empty(batch, state_width)
    actions = replay.actions.new_empty(batch, horizon, action_width)
    targets = replay.states.data.new_empty(batch, horizon, state_width)
    valid = replay.done.new_empty(batch, horizon)
    terminated = replay.terminated.new_empty(batch, horizon)
    block = triton.next_power_of_2(
        max(state_width, horizon * action_width, horizon * state_width)
    )
    _gather_windows[(batch,)](
        initial,
        actions,
        targets,
        valid,
        terminated,
        replay.states.data,
        replay.actions,
        replay.done,
        replay.terminated,
        rows,
        starts,
        state_width,
        action_width,
        horizon,
        replay.capacity,
        replay.num_envs,
        rows.stride(0),
        starts.stride(0),
        block,
        triton.next_power_of_2(horizon),
    )
    return Window(
        TaskState.from_flat(initial, replay.states.widths),
        actions,
        TaskState.from_flat(targets, replay.states.widths),
        valid,
        terminated,
    )
