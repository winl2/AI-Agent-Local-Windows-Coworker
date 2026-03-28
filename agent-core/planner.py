"""
planner.py — Task analysis, step decomposition, and execution mode control.

Execution modes:
  PLAN     → Print steps only, no actions taken
  DRY_RUN  → Simulate actions, print what would happen
  AUTO     → Execute low-risk tasks automatically; prompt for medium-risk
  CONFIRM  → Prompt user before every action (maximum safety)
"""

from enum import Enum


class Mode(Enum):
    PLAN    = "PLAN"
    DRY_RUN = "DRY_RUN"
    AUTO    = "AUTO"
    CONFIRM = "CONFIRM"
    # Legacy alias kept for backwards compatibility
    EXECUTE = "AUTO"


class Step:
    def __init__(self, index: int, description: str, action: str, params: dict):
        self.index       = index
        self.description = description
        self.action      = action       # e.g. "create_file", "run_shell"
        self.params      = params       # action-specific kwargs
        self.status      = "pending"    # pending | done | skipped | failed | blocked

    def __repr__(self):
        return f"Step {self.index}: [{self.status.upper()}] {self.description}"


class Plan:
    def __init__(self, goal: str, steps: list[Step]):
        self.goal  = goal
        self.steps = steps

    def display(self):
        print(f"\n=== PLAN: {self.goal} ===")
        for step in self.steps:
            print(f"  {step}")
        print()


class Planner:
    def __init__(self, mode: Mode = Mode.CONFIRM):
        self.mode = mode

    def set_mode(self, mode: Mode):
        self.mode = mode
        print(f"[Planner] Mode set to: {mode.value}")

    def create_plan(self, goal: str, steps_data: list[dict]) -> Plan:
        """
        Build a Plan from a goal string and a list of step dicts.
        Each dict: {"description": str, "action": str, "params": dict}
        """
        steps = [
            Step(i + 1, s["description"], s["action"], s.get("params", {}))
            for i, s in enumerate(steps_data)
        ]
        return Plan(goal, steps)

    def run(self, plan: Plan, executor) -> list[Step]:
        """
        Execute a plan according to the current mode.
        executor: Executor instance (has _guarded + policy built-in).
        """
        plan.display()

        if self.mode == Mode.PLAN:
            print("[Planner] PLAN MODE — no actions taken.\n")
            return plan.steps

        # Keep executor's agent_mode in sync with planner's mode
        executor.agent_mode = self.mode.value

        for step in plan.steps:
            print(f"\n>> {step}")

            if self.mode == Mode.DRY_RUN:
                print(f"   [DRY RUN] Would call: {step.action}({step.params})")
                step.status = "skipped"
                continue

            # AUTO or CONFIRM mode — executor's _guarded handles policy
            fn = getattr(executor, step.action, None)
            if fn is None:
                print(f"   [ERROR] Unknown action: {step.action}")
                step.status = "failed"
                continue
            try:
                result = fn(**step.params)
                # fn returns False/None when policy blocked it
                if result is False:
                    step.status = "blocked"
                else:
                    step.status = "done"
            except Exception as e:
                print(f"   [ERROR] {e}")
                step.status = "failed"

        return plan.steps
