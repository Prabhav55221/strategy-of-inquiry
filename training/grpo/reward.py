"""SOI GRPO reward terms (weighted and summed by GRPOConfig.reward_weights):
ss (solver sufficiency), phi_gain (required fact groups gained), action_cost, reask_cost, submit_penalty."""
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in ("agents", "environments/sara_ask", "evaluation"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

from ablation import GOAL_RE
from data import SARA_DIR, split_sections
from fact_metrics import required_groups

RESULT_RE = re.compile(r"RESULT=(\S+)")


class Reward:
    def __init__(self, cases_dir: Path, essential_facts: dict, action_cost: float = 0.5, reask_cost: float = 0.05,
                 no_submit_penalty: float = 0.5, action_budget: int = 25, timeout: int = 15,
                 gate_cost_on_success: bool = False):
        self.cases_dir = cases_dir
        self.essential_facts = essential_facts
        self.action_cost = action_cost
        self.reask_cost = reask_cost
        self.no_submit_penalty = no_submit_penalty
        self.action_budget = action_budget
        self.gate_cost_on_success = gate_cost_on_success
        self.timeout = timeout
        self.cache = {}
        self.lock = threading.Lock()
        self.solver_calls = 0

    def solver_sufficient(self, case_id: str, disclosed) -> bool:
        if not disclosed:
            return False
        key = (case_id, frozenset(disclosed))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        result = self._run_solver(case_id, key[1])
        with self.lock:
            self.cache[key] = result
            self.solver_calls += 1
        return result

    def _run_solver(self, case_id: str, disclosed: frozenset) -> bool:
        content = (self.cases_dir / f"{case_id}.pl").read_text()
        person, year, gold = GOAL_RE.search(content).groups()
        kept, idx = [], 0
        for line in split_sections(content)["Facts"]:
            stripped = line.strip()
            if stripped and not stripped.startswith(":-"):
                keep = f"f{idx}" in disclosed
                idx += 1
                if not keep:
                    continue
            kept.append(line)
        query = ("% Facts\n" + "\n".join(kept) + "\n% Test\n"
                 f':- ( tax("{person}",{year},X) -> format("RESULT=~w~n",[X]) '
                 f'; format("RESULT=NONE~n",[]) ), halt.\n')
        with tempfile.NamedTemporaryFile("w", suffix=".pl", delete=False) as f:
            f.write(query)
        try:
            out = subprocess.run(["swipl", f.name], cwd=SARA_DIR, capture_output=True, text=True,
                                 timeout=self.timeout).stdout
        except subprocess.TimeoutExpired:
            return False
        finally:
            os.unlink(f.name)
        match = RESULT_RE.search(out)
        return bool(match) and match.group(1) == str(int(gold))

    def phi(self, case_id: str, fact_sheet: list, disclosed) -> float:
        groups = required_groups({"fact_sheet": fact_sheet}, self.essential_facts[case_id])
        if not groups:
            return 0.0
        disclosed = set(disclosed)
        return sum(set(g["required_fact_ids"]) <= disclosed for g in groups) / len(groups)

    def score(self, case_id: str, fact_sheet: list, seed_ids, disclosed, actions: int, reasks: int,
              voluntary_submit: bool) -> dict:
        phi_start = self.phi(case_id, fact_sheet, seed_ids)
        phi_end = self.phi(case_id, fact_sheet, disclosed)
        ss = float(self.solver_sufficient(case_id, disclosed))
        action_cost = -self.action_cost * actions / self.action_budget
        return {"ss": ss, "phi_start": phi_start, "phi_end": phi_end, "phi_gain": phi_end - phi_start,
                "action_cost": action_cost * ss if self.gate_cost_on_success else action_cost,
                "reask_cost": -self.reask_cost * reasks,
                "submit_penalty": 0.0 if voluntary_submit else -self.no_submit_penalty}
