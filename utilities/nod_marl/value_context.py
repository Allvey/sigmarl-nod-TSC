"""Causal, detached opinion/history inputs for the policy Safety Value."""
import copy

import torch


CACHE_KEYS = (
    'nod_actor_edge_context', 'nod_actor_edge_mask', 'nod_actor_context_ready',
    'nod_opinion_active', 'nod_opinion_variance',
    'nod_future_lower_bound', 'nod_future_lower_valid',
)


@torch.no_grad()
def dense_value_context(td, state, context_dim):
    """Align observable edge histories by identity, not nearest-neighbor rank.

    The availability coordinate distinguishes missing history from zero opinion.
    History is useful even outside active conflicts; alpha has its own mask.
    """
    info = td.get(('agents', 'info'))
    cache = info.get('nod_actor_edge_context', None)
    ready = info.get('nod_actor_context_ready', None)
    n = state['g'].shape[-2]
    result = state['pair'].new_zeros(*state['pair'].shape[:-1], context_dim+1)
    if cache is None or ready is None:
        raise ValueError('Opinion-conditioned Value requires cached causal NOD inputs')
    if cache.shape[-1] != context_dim:
        raise ValueError('Safety Value opinion/history dimension mismatch')
    ids = info.get('nod_neighbor_indices').long()
    safe_ids = ids.clamp(0, n-1)
    counts = torch.zeros_like(state['mask'], dtype=torch.long)
    counts.scatter_add_(-1, safe_ids, ((ids >= 0) & (ids < n)).long())
    generations = state['other_gen'][..., :n].gather(-1, safe_ids)
    valid = ((ids >= 0) & (ids < n) & (counts.gather(-1, safe_ids) == 1)
             & info.get('nod_actor_edge_mask').bool() & ready.bool()
             & (info.get('nod_neighbor_generation').long() == generations)
             & state['mask'].gather(-1, safe_ids) & torch.isfinite(cache).all(-1))
    features = torch.cat((torch.where(valid.unsqueeze(-1), cache.detach(), 0.),
                          valid.to(cache.dtype).unsqueeze(-1)), -1)
    result.scatter_add_(-2, safe_ids.unsqueeze(-1).expand_as(features), features)
    return result


@torch.no_grad()
def prepare_value_successors(td, policy):
    """Materialize z/history at s' before either policy or NOD is updated.

    Interior successors reuse the next root's cache only for continuous lives
    and identical observations/neighbor ordering. The final successor is read
    once using a private copy of recurrent state; collection state is restored.
    No action is sampled, no future target enters an input, no RNG is consumed.
    """
    from .policy import NODActorInputModule
    modules = [m for m in policy.modules() if isinstance(m, NODActorInputModule)]
    if len(modules) != 1 or len(td.batch_size) != 2:
        raise ValueError('Value context requires one NOD input module and [env,time] rollout')
    module = modules[0]
    root = td.get(('agents', 'info'))
    nxt = td.get(('next', 'agents', 'info'))
    # Do not keep placeholder next-state caches from scenario.info().
    for key in CACHE_KEYS:
        value = root.get(key, None)
        if value is not None:
            nxt.set(key, torch.zeros_like(value))
    if td.shape[1] > 1:
        same = (nxt.get('nod_ego_generation')[:, :-1]
                == root.get('nod_ego_generation')[:, 1:])
        same = same.reshape(*td.shape[:1], td.shape[1]-1, -1)
        same &= (nxt.get('nod_neighbor_indices')[:, :-1]
                 == root.get('nod_neighbor_indices')[:, 1:]).all(-1)
        same &= (nxt.get('nod_neighbor_generation')[:, :-1]
                 == root.get('nod_neighbor_generation')[:, 1:]).all(-1)
        same &= torch.isclose(nxt.get('nod_world_pos')[:, :-1],
                              root.get('nod_world_pos')[:, 1:], atol=1e-7, rtol=0).all(-1)
        done = td.get(('next', 'done'))[:, :-1].reshape(td.shape[0], td.shape[1]-1, -1).any(-1)
        same &= ~done.unsqueeze(-1)
        for key in CACHE_KEYS:
            value = root.get(key, None)
            if value is not None:
                mask = same
                while mask.ndim < value.ndim:
                    mask = mask.unsqueeze(-1)
                nxt.get(key)[:, :-1] = torch.where(mask, value[:, 1:], 0.)
    manager = module.nod_manager
    online, responsibility = manager.online_state, manager.responsibility_state
    last = td[:, -1].get('next').clone()
    # Avoid a ready placeholder bypassing causal NOD evaluation.
    last.get(('agents', 'info', 'nod_actor_context_ready')).zero_()
    try:
        manager.online_state = copy.deepcopy(online)
        manager.responsibility_state = copy.deepcopy(responsibility)
        module(last)
        terminal = td.get(('next', 'done'))[:, -1].reshape(td.shape[0], -1).any(-1)
        for key in CACHE_KEYS:
            value = last.get(('agents', 'info', key), None)
            if value is not None:
                mask = ~terminal
                while mask.ndim < value.ndim:
                    mask = mask.unsqueeze(-1)
                nxt.get(key)[:, -1] = torch.where(mask, value, 0.)
    finally:
        manager.online_state, manager.responsibility_state = online, responsibility
    return td
