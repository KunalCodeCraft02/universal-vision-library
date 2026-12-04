"""Typed rule interfaces."""

from typing import Protocol, runtime_checkable

from universal_vision.rules.ast import RuleAST
from universal_vision.rules.evaluator import RuleResult
from universal_vision.scene.scene_state import SceneState


@runtime_checkable
class RuleEvaluator(Protocol):
    def evaluate(self, rule: RuleAST, scene: SceneState) -> tuple[RuleResult, ...]: ...
