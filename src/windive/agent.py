"""Real-time computer-use agent loop with per-line streaming execution & latency telemetry."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .actions import Action, SafetyGuard
from .capture import ScreenStreamer
from .input_ctrl import DryRunBackend, InputBackend, KillSwitch
from .local_verbs import dispatch_local_verb
from .providers import VisionProvider
from .stream_parser import IncrementalActionParser


@dataclass
class StepMetrics:
    step_index: int
    capture_ms: float = 0.0
    first_token_ms: Optional[float] = None
    first_command_ms: Optional[float] = None
    first_click_ms: Optional[float] = None
    total_ms: float = 0.0
    actions: List[Action] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    aborted: bool = False
    done_text: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "capture_ms": round(self.capture_ms, 2),
            "first_token_ms": round(self.first_token_ms, 2) if self.first_token_ms is not None else None,
            "first_command_ms": round(self.first_command_ms, 2) if self.first_command_ms is not None else None,
            "first_click_ms": round(self.first_click_ms, 2) if self.first_click_ms is not None else None,
            "total_ms": round(self.total_ms, 2),
            "actions": [a.to_dict() for a in self.actions],
            "logs": self.logs,
            "aborted": self.aborted,
            "done_text": self.done_text,
        }


@dataclass
class RunReport:
    goal: str
    mode: str  # "drive" | "dry-run"
    steps: List[StepMetrics] = field(default_factory=list)
    local_verb_used: bool = False
    aborted: bool = False
    completed: bool = False
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "mode": self.mode,
            "local_verb_used": self.local_verb_used,
            "aborted": self.aborted,
            "completed": self.completed,
            "summary": self.summary,
            "steps": [s.to_dict() for s in self.steps],
        }


class RealTimeAgent:
    """Executes streamed actions as each line arrives from the vision provider."""

    def __init__(
        self,
        provider: VisionProvider,
        streamer: Optional[ScreenStreamer] = None,
        backend: Optional[InputBackend] = None,
        guard: Optional[SafetyGuard] = None,
        kill_switch: Optional[KillSwitch] = None,
        dry_run: bool = False,
        on_confirm: Optional[Callable[[Action, str], bool]] = None,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.provider = provider
        self.streamer = streamer or ScreenStreamer()
        self.dry_run = dry_run
        self.backend: InputBackend = backend or DryRunBackend()
        self.guard = guard or SafetyGuard()
        self.kill_switch = kill_switch or KillSwitch()
        self.on_confirm = on_confirm
        self.on_event = on_event

    def _emit(self, msg: str) -> None:
        if self.on_event:
            self.on_event(msg)

    def _execute_action(self, act: Action, metrics: StepMetrics, t_turn_start: float) -> bool:
        """Execute a single parsed action. Returns True if ``done`` was reached."""
        if self.kill_switch.poll():
            metrics.aborted = True
            metrics.logs.append("aborted by kill-switch (double Escape)")
            return True

        now_ms = (time.perf_counter() - t_turn_start) * 1000.0
        if metrics.first_command_ms is None:
            metrics.first_command_ms = now_ms

        decision = self.guard.check(act)
        if not decision.allowed:
            approved = False
            if decision.requires_confirmation and self.on_confirm is not None:
                approved = bool(self.on_confirm(act, decision.reason))
            if not approved:
                msg = f"BLOCKED ({decision.reason}): {act.raw or act.kind}"
                metrics.logs.append(msg)
                self._emit(msg)
                return False

        metrics.actions.append(act)
        if act.kind == "done":
            metrics.done_text = act.text or "done"
            metrics.logs.append(f"DONE: {metrics.done_text}")
            self._emit(f"DONE: {metrics.done_text}")
            return True
        if act.kind == "say":
            metrics.logs.append(f"SAY: {act.text}")
            self._emit(f"SAY: {act.text}")
            return False
        if act.kind == "open":
            vr = dispatch_local_verb(f"open {act.text}", dry_run=self.dry_run)
            metrics.logs.append(vr.message)
            self._emit(vr.message)
            return False

        out = self.backend.execute(act)
        if act.kind in ("click", "double_click", "right_click") and metrics.first_click_ms is None:
            metrics.first_click_ms = (time.perf_counter() - t_turn_start) * 1000.0
        metrics.logs.append(out)
        self._emit(out)
        return False

    def run_step(self, goal: str, step_index: int = 1, history_note: str = "") -> StepMetrics:
        t_start = time.perf_counter()
        metrics = StepMetrics(step_index=step_index)
        if self.kill_switch.poll():
            metrics.aborted = True
            metrics.total_ms = (time.perf_counter() - t_start) * 1000.0
            return metrics

        frame = self.streamer.capture(force=True)
        assert frame is not None
        metrics.capture_ms = frame.capture_ms

        prompt = f"Goal: {goal}"
        if history_note:
            prompt += f"\nPrevious actions:\n{history_note}"
        prompt += f"\nScreen: {frame.screen_w}x{frame.screen_h}. Emit next action(s), one per line."

        parser = IncrementalActionParser()
        finished = False
        for chunk in self.provider.stream_actions(prompt, frame.data_url()):
            if metrics.first_token_ms is None:
                metrics.first_token_ms = (time.perf_counter() - t_start) * 1000.0
            if self.kill_switch.poll():
                metrics.aborted = True
                break
            for act in parser.feed(chunk):
                finished = self._execute_action(act, metrics, t_start)
                if finished:
                    break
            if finished or metrics.aborted:
                break

        if not finished and not metrics.aborted:
            for act in parser.flush():
                if self._execute_action(act, metrics, t_start):
                    break

        metrics.total_ms = (time.perf_counter() - t_start) * 1000.0
        return metrics

    def run(self, goal: str, max_steps: int = 8, allow_local_verb: bool = True) -> RunReport:
        report = RunReport(goal=goal, mode="dry-run" if self.dry_run else "drive")
        if allow_local_verb:
            vr = dispatch_local_verb(goal, dry_run=self.dry_run)
            if vr.handled:
                report.local_verb_used = True
                report.completed = vr.ok
                report.summary = vr.message
                step = StepMetrics(
                    step_index=1,
                    first_command_ms=vr.latency_ms,
                    total_ms=vr.latency_ms,
                    logs=[vr.message],
                    done_text=vr.message if vr.ok else None,
                )
                report.steps.append(step)
                return report

        recent_logs: List[str] = []
        for idx in range(1, max(1, max_steps) + 1):
            note = "\n".join(recent_logs[-6:])
            step = self.run_step(goal, step_index=idx, history_note=note)
            report.steps.append(step)
            recent_logs.extend(step.logs)
            if step.aborted:
                report.aborted = True
                report.summary = "Aborted by kill-switch"
                break
            if step.done_text is not None:
                report.completed = True
                report.summary = step.done_text
                break
        else:
            report.summary = f"Reached max_steps ({max_steps})"
        return report
