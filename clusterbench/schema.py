"""Typed data contracts for CAN telemetry states, visibility proofs, tasks, and evaluations."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TellTaleColor(str, Enum):
    OFF = "off"
    RED = "red"
    AMBER = "amber"
    GREEN = "green"
    BLUE = "blue"


class TellTaleId(str, Enum):
    CHECK_ENGINE = "check_engine"
    ABS = "abs"
    AIRBAG = "airbag"
    PARKING_BRAKE = "parking_brake"
    OIL_PRESSURE = "oil_pressure"
    BATTERY = "battery"
    COOLANT_TEMP = "coolant_temp"
    TPMS = "tpms"
    SEATBELT = "seatbelt"
    HIGH_BEAM = "high_beam"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    ESC = "esc"
    LANE_ASSIST = "lane_assist"


TELLTALE_DEFAULT_COLORS: dict[TellTaleId, TellTaleColor] = {
    TellTaleId.CHECK_ENGINE: TellTaleColor.AMBER,
    TellTaleId.ABS: TellTaleColor.AMBER,
    TellTaleId.AIRBAG: TellTaleColor.RED,
    TellTaleId.PARKING_BRAKE: TellTaleColor.RED,
    TellTaleId.OIL_PRESSURE: TellTaleColor.RED,
    TellTaleId.BATTERY: TellTaleColor.RED,
    TellTaleId.COOLANT_TEMP: TellTaleColor.RED,
    TellTaleId.TPMS: TellTaleColor.AMBER,
    TellTaleId.SEATBELT: TellTaleColor.RED,
    TellTaleId.HIGH_BEAM: TellTaleColor.BLUE,
    TellTaleId.TURN_LEFT: TellTaleColor.GREEN,
    TellTaleId.TURN_RIGHT: TellTaleColor.GREEN,
    TellTaleId.ESC: TellTaleColor.AMBER,
    TellTaleId.LANE_ASSIST: TellTaleColor.GREEN,
}


TELLTALE_HUMAN_NAMES: dict[TellTaleId, str] = {
    TellTaleId.CHECK_ENGINE: "Check Engine (MIL)",
    TellTaleId.ABS: "ABS",
    TellTaleId.AIRBAG: "Airbag / SRS",
    TellTaleId.PARKING_BRAKE: "Parking / Brake System",
    TellTaleId.OIL_PRESSURE: "Low Oil Pressure",
    TellTaleId.BATTERY: "Battery / Charging Fault",
    TellTaleId.COOLANT_TEMP: "Coolant Overheat",
    TellTaleId.TPMS: "Tire Pressure (TPMS)",
    TellTaleId.SEATBELT: "Seatbelt Unfastened",
    TellTaleId.HIGH_BEAM: "High Beam Headlight",
    TellTaleId.TURN_LEFT: "Left Turn Indicator",
    TellTaleId.TURN_RIGHT: "Right Turn Indicator",
    TellTaleId.ESC: "Traction / ESC",
    TellTaleId.LANE_ASSIST: "Lane Keep Assist",
}


class LayoutVariant(str, Enum):
    DUAL_DIAL_SPORT = "dual_dial_sport"
    CENTRAL_SPEED_COMPACT = "central_speed_compact"
    HYBRID_COCKPIT = "hybrid_cockpit"


class ClusterTheme(str, Enum):
    OEM_COBALT = "oem_cobalt"
    SPORT_CRIMSON = "sport_crimson"
    ECO_EMERALD = "eco_emerald"


class PerturbationType(str, Enum):
    CLEAN = "clean"
    SUN_GLARE = "sun_glare"
    NIGHT_DIM = "night_dim"
    HUD_CLUTTER = "hud_clutter"
    MOTION_HAZE = "motion_haze"


class DifficultyTier(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class TaskFamily(str, Enum):
    ANALOG_NEEDLE_READING = "analog_needle_reading"
    TELLTALE_COLOR_COUNTING = "telltale_color_counting"
    GAUGE_DIGITAL_DISCREPANCY = "gauge_digital_discrepancy"
    SAFETY_RULE_COMPLIANCE = "safety_rule_compliance"
    TEMPORAL_STATE_DELTA = "temporal_state_delta"


class FaultType(str, Enum):
    NONE = "none"
    SPEED_NEEDLE_MISMATCH = "speed_needle_mismatch"
    MISSING_OVERHEAT_TELLTALE = "missing_overheat_telltale"
    PRNDL_SPEED_CONFLICT = "prndl_speed_conflict"
    REDLINE_OVERREV_UNFLAGGED = "redline_overrev_unflagged"


class TellTaleState(BaseModel):
    id: TellTaleId
    color: TellTaleColor
    active: bool = True


class MFDTelemetry(BaseModel):
    odometer_km: int = Field(ge=0, le=999999)
    trip_km: float = Field(ge=0.0, le=9999.9)
    outside_temp_c: int = Field(ge=-40, le=60)
    range_km: int = Field(ge=0, le=1200)
    tire_psi: int = Field(ge=18, le=50)
    clock_str: str = "14:25"


class PerturbationConfig(BaseModel):
    perturbation: PerturbationType = PerturbationType.CLEAN
    glare_angle_deg: float = 35.0
    glare_intensity: float = 0.0
    glare_center_x_norm: float = 0.65
    glare_center_y_norm: float = 0.25
    dim_factor: float = 1.0
    blur_radius: float = 0.0
    noise_sigma: float = 0.0
    show_ghost_telltales: bool = False


class CANState(BaseModel):
    state_id: str
    seed: int
    layout: LayoutVariant = LayoutVariant.DUAL_DIAL_SPORT
    theme: ClusterTheme = ClusterTheme.OEM_COBALT
    analog_speed_kmh: float = Field(ge=0.0, le=240.0)
    digital_speed_kmh: int | None = Field(default=None, ge=0, le=240)
    hide_digital_speed: bool = False
    rpm: int = Field(ge=0, le=8000)
    gear: Literal["P", "R", "N", "D", "S"] = "D"
    coolant_temp_c: float = Field(ge=40.0, le=135.0)
    fuel_pct: float = Field(ge=0.0, le=100.0)
    battery_v: float = Field(ge=10.5, le=15.0)
    telltales: list[TellTaleState] = Field(default_factory=list)
    mfd: MFDTelemetry
    injected_fault: FaultType = FaultType.NONE
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)

    def active_telltales(self) -> list[TellTaleState]:
        return [t for t in self.telltales if t.active and t.color != TellTaleColor.OFF]

    def active_ids_by_color(self, color: TellTaleColor) -> list[TellTaleId]:
        return [t.id for t in self.telltales if t.active and t.color == color]


class BoundingBox(BaseModel):
    label: str
    category: str
    x1: int
    y1: int
    x2: int
    y2: int
    contrast_delta: float = 0.0
    contrast_ratio: float = 0.0
    visible: bool = True

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


class VisibilityProof(BaseModel):
    passed: bool
    min_contrast_delta: float
    min_contrast_ratio: float
    max_iou_overlap: float
    checked_regions: list[BoundingBox]
    failure_reasons: list[str] = Field(default_factory=list)


class AnswerSpec(BaseModel):
    answer_type: Literal["number", "integer", "yes_no", "enum", "set"]
    ground_truth: Any
    tolerance: float | None = None
    allowed_choices: list[str] | None = None
    explanation: str


class ClusterTask(BaseModel):
    task_id: str
    family: TaskFamily
    difficulty: DifficultyTier
    perturbation: PerturbationType
    layout: LayoutVariant
    image_path: str
    secondary_image_path: str | None = None
    question: str
    answer_spec: AnswerSpec
    can_state: CANState
    secondary_can_state: CANState | None = None
    visibility_proof: VisibilityProof
    evidence_regions: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task_id: str
    model_name: str
    mode: Literal["multimodal", "text_only_blind", "oracle", "heuristic"]
    raw_response: str
    parsed_answer: Any
    is_correct: bool
    score: float = Field(ge=0.0, le=1.0)
    error_type: str = "none"
    latency_ms: float = 0.0
