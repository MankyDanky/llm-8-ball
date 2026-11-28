"""Pooltool 0.6.0 Stronge cushion resolver with a unilateral-contact guard.

The Stronge model requires an *approaching* ball (normal contact velocity < 0).
Pooltool's event detector can still report a cushion event for a ball departing a
nearby cushion, particularly at a pocket jaw. Such an event has no impact: it
must not reverse the ball or count as a legal rail contact. Approaching events
use Pooltool's original Stronge solver, unchanged.

This module is an isolated candidate. No existing game or uploaded spec imports
it; a future spec must explicitly select these simulate/score functions.
"""

from __future__ import annotations

import attrs
import numpy as np
import pooltool as pt
import pooltool.ptmath as ptmath
from pooltool.events import Event, EventType
from pooltool.evolution.event_based.simulate import DEFAULT_ENGINE
from pooltool.physics.engine import PhysicsEngine
from pooltool.physics.resolve.ball_cushion.stronge_compliant.model import (
    StrongeCompliantCircular,
    StrongeCompliantLinear,
)
from pooltool.constants import pocketed

try:
    # In a staged v8 runtime the unmodified engine is retained under this name,
    # while physics_v2.engine is a compatibility shim for all existing imports.
    from physics_v2._v8_original_engine import (
        Action, TABLE, score as original_score, validate_task,
    )
except ModuleNotFoundError as exc:
    if exc.name != "physics_v2._v8_original_engine":
        raise
    from physics_v2.engine import Action, TABLE, score as original_score, validate_task


def _contact_normal_velocity(ball: pt.Ball, cushion: object) -> float:
    """Use exactly the contact normal and surface velocity used by Stronge."""
    normal = cushion.get_normal_3d(ball.xyz)
    contact_velocity = ptmath.surface_velocity(ball.state.rvw, -normal, ball.params.R)
    normal_velocity, _, _ = ptmath.decompose_normal_tangent(
        contact_velocity, normal, True
    )
    return float(normal_velocity)


def _resolve_if_approaching(strategy: object, ball: pt.Ball, cushion: object,
                            inplace: bool) -> tuple[pt.Ball, object]:
    if not inplace:
        ball, cushion = ball.copy(), cushion.copy()

    # A separating contact is a detection artifact, not a physical collision.
    # Leave *all* position and motion components untouched so that no jump can
    # appear in the replay or its next state.
    if _contact_normal_velocity(ball, cushion) >= 0:
        return ball, cushion

    before_kiss = ball.state.copy()
    ball = strategy.make_kiss(ball, cushion)
    # The tiny make_kiss correction can move a near-tangent ball across the
    # cushion's normal. In that case undo the correction and skip the impulse.
    if _contact_normal_velocity(ball, cushion) >= 0:
        ball.state = before_kiss
        return ball, cushion
    return strategy.solve(ball, cushion)


class GuardedStrongeLinear(StrongeCompliantLinear):
    def resolve(self, ball: pt.Ball, cushion: object,
                inplace: bool = False) -> tuple[pt.Ball, object]:
        return _resolve_if_approaching(self, ball, cushion, inplace)


class GuardedStrongeCircular(StrongeCompliantCircular):
    def resolve(self, ball: pt.Ball, cushion: object,
                inplace: bool = False) -> tuple[pt.Ball, object]:
        return _resolve_if_approaching(self, ball, cushion, inplace)


def guarded_engine() -> PhysicsEngine:
    """Clone the current default engine, replacing only the cushion strategies."""
    resolver = DEFAULT_ENGINE.resolver
    linear = resolver.ball_linear_cushion
    circular = resolver.ball_circular_cushion
    if not isinstance(linear, StrongeCompliantLinear) or not isinstance(
        circular, StrongeCompliantCircular
    ):
        raise RuntimeError("Pooltool's default cushion models changed; review the guard")
    return PhysicsEngine(attrs.evolve(
        resolver,
        ball_linear_cushion=GuardedStrongeLinear(omega_ratio=linear.omega_ratio),
        ball_circular_cushion=GuardedStrongeCircular(omega_ratio=circular.omega_ratio),
    ))


ENGINE = guarded_engine()


class PhysicsStateError(RuntimeError):
    """Pooltool produced a non-pocketed ball outside a playable next state."""


def validate_system_state(system: pt.System) -> None:
    """Reject impossible results before a game stores or grades their positions.

    The pocket jaws permit a small overhang beyond the cloth. These bounds are
    the same ones ``physics_v2.engine.validate_task`` applies to the next shot.
    Pocketed balls are exempt because Pooltool moves them out of play.
    """
    for name, ball in system.balls.items():
        if ball.state.s == pocketed:
            continue
        state = ball.state.rvw
        x, y = map(float, state[0][:2])
        if (not np.isfinite(state).all() or
                not (-0.08 < x < TABLE.w + 0.08 and
                     -0.08 < y < TABLE.l + 0.08)):
            raise PhysicsStateError(
                f"Pooltool left non-pocketed ball {name} outside the playable table "
                f"at ({x:.5f}, {y:.5f})"
            )


def simulate(task: dict, action: Action) -> pt.System:
    """Run the same table, cue controls and Pooltool physics with guarded contacts."""
    validate_task(task)
    balls = {ball["id"]: pt.Ball.create(ball["id"], xy=(ball["x"], ball["y"]))
             for ball in task["balls"]}
    if action.cue_x is not None:
        balls["cue"] = pt.Ball.create("cue", xy=(action.cue_x, action.cue_y))
    system = pt.System(table=TABLE, balls=balls, cue=pt.Cue(cue_ball_id="cue"))
    system.cue.set_state(
        V0=0.35 + 6.0 * action.power,
        phi=action.angle_deg,
        theta=action.elevation_deg,
        a=action.side_spin,
        b=action.top_spin,
    )
    pt.simulate(system, engine=ENGINE, inplace=True, max_events=5000)
    validate_system_state(system)
    return system


def _is_separating_noop(event: Event, system: pt.System) -> bool:
    if event.event_type not in {
        EventType.BALL_LINEAR_CUSHION, EventType.BALL_CIRCULAR_CUSHION
    }:
        return False
    ball_id, cushion_id = event.ids
    initial = event.get_ball(ball_id, initial=True)
    final = event.get_ball(ball_id, initial=False)
    if initial.state.s != final.state.s or not np.array_equal(
        initial.state.rvw, final.state.rvw
    ):
        return False
    cushions = (system.table.cushion_segments.linear if
                event.event_type == EventType.BALL_LINEAR_CUSHION else
                system.table.cushion_segments.circular)
    return _contact_normal_velocity(initial, cushions[cushion_id]) >= 0


def score(task: dict, action: Action, system: pt.System | None = None
          ) -> tuple[float, dict]:
    """Use the original rules while excluding zero-impulse phantom rail events."""
    system = simulate(task, action) if system is None else system
    validate_system_state(system)
    real_events = [event for event in system.events
                   if not _is_separating_noop(event, system)]
    filtered = attrs.evolve(system, events=real_events)
    reward, details = original_score(task, action, filtered)
    details["ignored_separating_cushion_events"] = len(system.events) - len(real_events)
    return reward, details
