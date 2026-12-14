"""Constant delays at policy ticks; only one manually reset environment is supported."""
from collections import deque
from dataclasses import dataclass

import torch


# One explicit published layout, checked against native observation-manager metadata.
ACTOR_TERMS = (('base_lin_vel', 3), ('base_ang_vel', 3), ('projected_gravity', 3),
               ('joint_pos', 29), ('joint_vel', 29), ('actions', 29), ('command', 3))


def _term_slices(terms) -> dict[str, slice]:
    slices, start = {}, 0
    for name, width in terms:
        slices[name] = slice(start, start + width)
        start += width
    return slices


def validate_actor_layout(manager) -> dict[str, slice]:
    """Derive slices from native names/dimensions and reject a changed contract."""
    names = list(manager.active_terms['actor'])
    dims = [tuple(d) for d in manager.group_obs_term_dim['actor']]
    if names != [n for n, _ in ACTOR_TERMS] or dims != [(d,) for _, d in ACTOR_TERMS]:
        raise ValueError(f'Expected published 99-input G1 layout, got {list(zip(names, dims))}')
    group = manager.cfg['actor']
    if not group.concatenate_terms or group.concatenate_dim != -1:
        raise ValueError('Actor requires flat concatenated terms')
    for name in names:
        term = manager.get_term_cfg('actor', name)
        if term.history_length or term.delay_min_lag or term.delay_max_lag:
            raise ValueError('Native actor history/delays would duplicate the experiment protocol')
    return _term_slices([(name, width) for name, (width,) in zip(names, dims)])


@dataclass
class Packet:
    value: torch.Tensor
    issued_tick: int | None
    sensor_tick: int | None
    action_padding: bool = False
    sensor_padding: bool = False


class ConstantDelays:
    """Read-only assembly; advance() commits exactly one tick before env.step().

    Queue storage and every returned tensor own their data. No native cache is changed.
    Previous action means previous *issued* normalized policy action, even when delayed.
    """

    def __init__(self, observation_delay_steps: int, action_delay_steps: int,
                 actor_layout: dict[str, slice] | None = None):
        for value in (observation_delay_steps, action_delay_steps):
            if type(value) is not int or value < 0:
                raise ValueError('Delays must be nonnegative integer control ticks')
        self.observation_delay_steps = observation_delay_steps
        self.action_delay_steps = action_delay_steps
        layout = actor_layout if actor_layout is not None else _term_slices(ACTOR_TERMS)
        self.sensor_slice = slice(0, layout['actions'].start)
        self.previous_slice = layout['actions']
        self.actor_width = layout['command'].stop
        self.action_width = self.previous_slice.stop - self.previous_slice.start
        self.tick = 0
        self.sensors = deque()
        self.actions = deque()
        self.previous_issued = None

    def reset(self, actor: torch.Tensor) -> None:
        if actor.shape != (1, self.actor_width) or not torch.isfinite(actor).all():
            raise ValueError('Delay evaluation requires a finite (1, 99) actor observation')
        self.tick = 0
        self.previous_issued = torch.zeros_like(actor[:, self.previous_slice])
        self.sensors = deque(Packet(actor[:, self.sensor_slice].clone(), None, None, sensor_padding=True)
                             for _ in range(self.observation_delay_steps))
        self.actions = deque(Packet(self.previous_issued.clone(), None, None, True, True)
                             for _ in range(self.action_delay_steps))

    def sensor_source(self) -> tuple[int | None, bool]:
        if not self.observation_delay_steps:
            return self.tick, False
        packet = self.sensors[0]
        return packet.sensor_tick, packet.sensor_padding

    def actor_input(self, current: torch.Tensor) -> torch.Tensor:
        if self.previous_issued is None:
            raise RuntimeError('reset must precede assembly')
        actor = current.clone()
        if self.observation_delay_steps:
            actor[:, self.sensor_slice] = self.sensors[0].value
        actor[:, self.previous_slice] = self.previous_issued
        return actor

    def advance(self, current: torch.Tensor, issued: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Select normalized robot input and commit history, with no scaling or reordering."""
        if issued.shape != (1, self.action_width) or not torch.isfinite(issued).all():
            raise ValueError('Expected finite normalized G1 actions (1, 29)')
        sensor_tick, sensor_padding = self.sensor_source()
        packet = Packet(issued.detach().clone(), self.tick, sensor_tick, False, sensor_padding)
        selected = self.actions.popleft() if self.action_delay_steps else packet
        if self.action_delay_steps:
            self.actions.append(packet)
        if self.observation_delay_steps:
            self.sensors.popleft()
            self.sensors.append(Packet(current[:, self.sensor_slice].detach().clone(), self.tick, self.tick))
        trace = {'tick': self.tick, 'selection_tick': self.tick, 'application_tick': self.tick,
                 'issued_action_tick': self.tick, 'actor_sensor_selection_tick': self.tick,
                 'actor_sensor_tick': sensor_tick, 'actor_sensor_padding': sensor_padding,
                 'actor_sensor_age_steps': None if sensor_tick is None else self.tick - sensor_tick,
                 'selected_action_issued_tick': selected.issued_tick,
                 'selected_action_sensor_tick': selected.sensor_tick,
                 'action_padding': selected.action_padding, 'sensor_padding': selected.sensor_padding,
                 'action_age_steps': None if selected.issued_tick is None else self.tick - selected.issued_tick,
                 'measurement_age_steps': None if selected.sensor_tick is None else self.tick - selected.sensor_tick}
        self.previous_issued = issued.detach().clone()
        self.tick += 1
        return selected.value.clone(), trace
