class CurriculumController:
    """Success-rate-gated curriculum controller for EFnav training."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(cfg is not None and cfg.get("enabled", False))
        self.stages = list(cfg.get("stages", [])) if self.enabled else []
        self.stage_index = int(cfg.get("start_stage", 0)) if self.enabled else 0
        self.promote_patience = max(int(cfg.get("promote_patience", 1)), 1) if self.enabled else 1
        self.promote_counter = 0
        self.completed = False

        if self.enabled:
            if not self.stages:
                raise ValueError("curriculum.enabled=true but curriculum.stages is empty")
            if self.stage_index < 0 or self.stage_index >= len(self.stages):
                raise ValueError(
                    f"curriculum.start_stage={self.stage_index} is out of range "
                    f"for {len(self.stages)} stages"
                )

    @property
    def current_stage(self):
        if not self.enabled:
            return None
        return self.stages[self.stage_index]

    @property
    def current_stage_name(self) -> str:
        stage = self.current_stage
        if stage is None:
            return "disabled"
        return str(stage.get("name", f"stage_{self.stage_index}"))

    def update(self, eval_info: dict):
        """Update curriculum metrics and promote if the current stage is solved."""
        if not self.enabled:
            return False, None

        reach_goal = float(eval_info.get("eval/stats.reach_goal", 0.0))
        stage = self.current_stage
        target_reach_goal = float(stage.get("promote_reach_goal", 1.0))
        solved = reach_goal >= target_reach_goal
        self.promote_counter = self.promote_counter + 1 if solved else 0

        if self.promote_counter < self.promote_patience:
            return False, self.current_stage
        if self.stage_index >= len(self.stages) - 1:
            self.completed = True
            return False, self.current_stage

        self.stage_index += 1
        self.promote_counter = 0
        return True, self.current_stage

    def log_info(self, total_frames: int) -> dict:
        if not self.enabled:
            return {}

        stage = self.current_stage
        return {
            "curriculum/stage_id": self.stage_index,
            "curriculum/static_obstacles": int(stage.get("static_obstacles", 0)),
            "curriculum/dynamic_obstacles": int(stage.get("dynamic_obstacles", 0)),
            "curriculum/lr_scale": float(stage.get("lr_scale", 1.0)),
            "curriculum/promote_counter": self.promote_counter,
            "curriculum/completed": int(self.completed),
            "curriculum/stage_frames": int(total_frames),
        }
