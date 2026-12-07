#!/usr/bin/env python3
"""Explainable LSTM for AFL match-outcome prediction - replication pipeline.

Re-implements Yang & Wesemann, "Explainable LSTM for AFL Match Outcome Prediction" (Maincode, 2025) on the two
fitzRoy extracts written by lstm_data_workflow.Rmd:
    LSTM_PRD_GAME_RESULTS.csv     two rows per match (home and away perspective)
    LSTM_FTG_Team_Stat_Agg.csv    team totals per match (disposals, marks, tackles, inside-50s, contested possessions)

QUICK START
    pip install numpy polars tensorflow optuna scikit-learn
    python afl_lstm_replication.py audit --leak-check             # data checks, sample counts, feature list
    python afl_lstm_replication.py run                            # paper network, paper protocol (random split, §2.4)
    python afl_lstm_replication.py run --protocol walk_forward    # sequential CV: fit on seasons < S, test on season S
    python afl_lstm_replication.py run --baselines --explain      # Fig. 2a baselines, grouped Shapley, case study
    python afl_lstm_replication.py search --n-trials 60           # Optuna over the unresolved choices listed below
    python afl_lstm_replication.py search --estimator logreg --n-trials 300    # same search, ~1 s per trial surrogate
    python afl_lstm_replication.py run --config afl_runs/search_<stamp>/best_config.json
    python afl_lstm_replication.py ablate --extra clearances hit_outs          # test new columns (ADDING FEATURES)
  Override any setting with  --set section.field=value ...   e.g.  --set features.elo_mode=per_step split.repeats=5
  Estimators: paper | lstm | logreg | random_forest | svm.  Outputs (metrics JSON, predictions CSV, config) go to --out-dir.

VERIFICATION STATUS - read before trusting a number
  Executed on the supplied CSVs while this file was written: everything except the Polars read/join in section 3 and
  the Keras code in section 8 - i.e. the repairs, feature engine, sequences, splits, scaling, metrics, Shapley /
  what-if, leak check, search loop, ablation and CLI, driven by the scikit-learn estimators. Feature values were checked against an independent pandas calculation, and the leak check passes.
  NOT executed: the Polars loader (section 3), the Keras models (section 8) and the real Optuna driver - none of the
  three packages could be installed where this was written. They were exercised only through stand-ins that check
  call names and array shapes. Expect to fix a typo-level issue on first run; the paper network has never been trained
  by this code, so no accuracy for it is quoted anywhere below.

WHAT TO EXPECT  (surrogate numbers: --estimator logreg, 2000-2025, five random re-splits unless stated)
  no look-ahead, paper protocol              accuracy 0.666 +/- 0.016   AUC 0.723      (about 500 test games per split)
  no look-ahead, chronological test          accuracy 0.663             AUC 0.745
  2026 season, never used in fitting         accuracy about 0.70        AUC about 0.79 (218 games)
  reference tips                             home side 0.573; higher pre-game Elo about 0.65
  paper                                      accuracy 0.757             AUC 0.850      (its own plain LSTM: 0.685)
  The paper's figures were only approached here by letting the target match leak into its own inputs:
    --lookahead elo_post_game  (with features.elo_mov=none)   0.745 +/- 0.013   AUC 0.830
    --lookahead rows_as_fixtures                              0.808 +/- 0.011   AUC 0.874  (mirrored rows 0.993, others 0.622)
    --lookahead venue_global   (with features.venue_mode=target)   0.679        AUC 0.744
  This shows such numbers CAN arise from look-ahead on this data; it does not show which, if any, the authors had.
  Two further gaps cannot be closed with this data:
  * Test-set size. 2000-2025 gives 4,990 sequences, so a 10 % test split is about 500 games; the paper's 1,269 implies
    about 12,700 sequences (split.test_fraction=0.25 reproduces the size, not the protocol).
  * Case study. The paper's inputs for the 2025 Grand Final do not match the real fixtures: it reports Geelong 7-3 at
    +29.0 and Brisbane 6-4 at +16.9 over their last ten games (actual: 9-1 at +46.0 and 7-3 at +11.7) and Elo 1601 v
    1682 (a chronological K=32 Elo gives 1693 v 1710), and its team averages (disposals about 435-480 per side against
    about 355 here) are on a different scale. A different probability from the paper's 53.4 % is therefore expected.

AMBIGUITY REGISTER  (what the paper leaves open -> default here; [S] = explored by `search`)
  A1  Data window. Not stated.  -> samples from 2000-2025 (the paper pre-dates 2026); 2026 is scored as an untouched
      forward test. Elo, venue records and rolling form always warm up on every loaded row; `data.sample_start_season`
      only decides which matches become samples. [S]
  A2  Which side is "Team 1". Not stated (the SHAP base value of 0.425 is close to the away-side win rate, 0.42).
      -> the home side (the first-listed team); features.team1 = home | away | random. [S]
  A3  Minimum history. §2.3 needs L=12 prior games for both teams; §3.1.1 zero-pads and masks shorter histories.
      -> features.min_history=12 (no padding). Smaller values switch on left-padding and the masked model path. [S]
  A4  Window alignment of the rolling / momentum features at each step. §2.2.4's formula uses games strictly before
      the step.  -> "prior"; "inclusive" ends the window at the step's own game. Both are leak-free. [S]
  A5  Elo. K=32 and 1500 are given; the margin refinement is "sigmoid(alpha*m) or K*log(1+|m|/c)" with alpha and c
      unstated.  -> log with c=10; none / log / sigmoid and the constants are searched. No home-ground term and no
      between-season regression, because the paper has neither. [S]
  A6  Elo placement. §2.2.1 calls the ratings static (optionally broadcast over the steps); the §2.3 table lists
      "current ELO" per step.  -> the pre-game rating of the match being predicted, broadcast; "per_step" uses each
      past game's own pre-game rating. [S]
  A7  Venue advantage. §2.2.2 does not say which venue (each past game's, or the upcoming one), as of when, or how
      many games are "sufficient".  -> each past game's venue, counted only from earlier games, 0.5 below 3 games.
      A table built on the whole file is look-ahead and sits behind --lookahead venue_global. [S]
  A8  Static covariates (R1, R2, dR, p_elo) appended to z are an ablation in §3.1.4.  -> off. [S]
  A9  Split. §2.4: random 10 % test, then 80/20 train/validation.  -> as written, but assigned per MATCH by a hash of
      (seed, match_id), so a match keeps its partition when other settings change and `search` compares like with
      like; partition sizes are therefore approximate. `split.repeats` re-splits to show the spread (about +/- 1.6
      points of accuracy). --protocol chronological | walk_forward give forward-looking estimates.
  A10 Callbacks. "with callbacks"; only early stopping (patience 25, best weights) is described.
      -> early stopping plus ReduceLROnPlateau (factor 0.5, patience 10). [S]
  A11 "Coin-flip adjusted" accuracy is never defined.  -> accuracy after setting aside the 16 % least confident tips
      (16 % is the paper's coin-flip share); a fixed-band table (|p-0.5| cut at 0.10 / 0.20 / 0.35) is also printed.
      It is a selective metric: it rises for any model, so compare it only with the paper's 0.805, not with tipping
      accuracy elsewhere.
  A12 Explanations. The paper uses Deep SHAP and then sums into seven groups.  -> exact Shapley values with the seven
      Table-1 groups as players (all 128 coalitions against a background sample): the same quantity as eq. 1 at group
      level, independent of layer support in `shap`. The player-level "key forward" what-if cannot be rebuilt from
      team totals; a group-level what-if is provided instead.
  A13 Baselines (LSTM, random forest, SVM) are unspecified.  -> one 64-unit LSTM on both teams' steps; forest and SVM
      on [last step | mean over steps] of each team.
  A14 Draws. y = 1[S1 > S2], so a draw is a Team-1 loss, as in the paper.
  A15 The 10-game window of §2.2.4 is absent from the 38-feature list of §2.3.  -> not built.
  A16 "margin" and "score - opp_score" are the same number, and "disposals - 450" is `disposals` shifted; both are
      kept so the tensor has the paper's 38 columns. Positional encodings (an ablation, off in the paper) are not
      implemented; focal loss and class weights are available under train.*.

DATA NOTES  (from the audit of the supplied files)
  * 5,329 matches, 2000-2026, two rows each; every result row has statistics; no nulls.
  * The 2026 Grand Final (match 17056) has every team statistic exactly doubled (716 and 616 disposals) - duplicated
    player rows upstream. It is detected and halved on load (data.fix_doubled_stats).
  * The results file has two rows per match. This script builds ONE sample per match. Treating each row as a fixture
    while appending to team histories row by row puts the match itself into the mirrored row's sequence; that is the
    `rows_as_fixtures` look-ahead above.

ADDING FEATURES
  1. Add the column to either CSV (one value per team per match).
  2. Register it in EXTRA_STATS (section 2): kind="history" for anything only known after the match (used through
     past games, raw + rolling means), kind="pregame" for anything known before the bounce (the upcoming match's
     value is used). Or skip registration and pass --extra auto for new columns of the statistics file.
  3. `audit --leak-check --extra <names>` then `ablate --extra <names>` (add --estimator logreg for a quick first read).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

LOG = logging.getLogger("afl")


# =============================================================================
# 0. NUMBERS REPORTED IN THE PAPER (targets for the comparison tables)
# =============================================================================
PAPER = {
    "accuracy": 0.757,             # §4  raw accuracy on 1,269 test games
    "auc": 0.850,                  # §4 / Fig. 3
    "adjusted_accuracy": 0.805,    # §4  "coin-flip adjusted"
    "coinflip_share": 0.16,        # §4  share of games treated as coin flips
    "n_test": 1269,
    "category_accuracy": {"highly": 0.958, "moderately": 0.747, "slightly": 0.718, "coin_flip": 0.502},  # Fig. 2b
    "baselines": {"lstm": 0.685, "random_forest": 0.609, "svm": 0.604},                                # Fig. 2a
    "group_mean_abs_shap": {       # Fig. 4a
        "Scoring_Performance": 0.0701, "Team_Form": 0.0434, "Ball_Movement": 0.0362, "Context_Factors": 0.0338,
        "Contest_Pressure": 0.0253, "Forward_Pressure": 0.0119, "Team_Strength": 0.0112},
    "case_study_p_team1": 0.534,   # §5.3 Geelong v Brisbane Lions, 2025 Grand Final
}

# Aggregate feature groups, paper Table 1.
G_SCORE, G_FORM, G_BALL, G_CONTEXT = "Scoring_Performance", "Team_Form", "Ball_Movement", "Context_Factors"
G_CONTEST, G_FORWARD, G_STRENGTH, G_EXTRA = "Contest_Pressure", "Forward_Pressure", "Team_Strength", "Extra"


# =============================================================================
# 1. CONFIGURATION  (every default is the paper's value, or the documented
#    resolution of an ambiguity - see the register at the top of the file)
# =============================================================================
@dataclass(frozen=True)
class DataConfig:
    results_csv: str = "LSTM_PRD_GAME_RESULTS.csv"
    stats_csv: str = "LSTM_FTG_Team_Stat_Agg.csv"
    sample_start_season: int = 2000          # A1  first season that supplies train/val/test matches
    sample_end_season: int = 2025            # A1  last season the paper could have seen
    forward_seasons: tuple = (2026,)         # A1  never used for fitting/selection; scored as a true forward test
    fix_doubled_stats: str = "halve"         # "halve" | "keep"  (see DATA NOTES: 2026 Grand Final is double-counted)
    doubled_ratio: float = 1.6               # a match is "doubled" when every stat of both teams is >= ratio x season median
    case_study: tuple = ("2025-09-27", "Geelong", "Brisbane Lions")   # §5.3; () disables. Excluded from train/val/test.


@dataclass(frozen=True)
class FeatureConfig:
    seq_len: int = 12                        # §2.3  L
    min_history: int = 12                    # A3   == seq_len -> §2.3 (no padding); < seq_len -> §3.1.1 (left-pad + mask)
    team1: str = "home"                      # A2   "home" | "away" | "random"
    mirror_train: bool = False               #      add swapped copies of TRAINING matches only (leak-safe augmentation)
    window_alignment: str = "prior"          # A4   "prior" (games strictly before the step, §2.2.4) | "inclusive"
    elo_k: float = 32.0                      # §2.2.1
    elo_init: float = 1500.0                 # §2.2.1
    elo_mov: str = "log"                     # A5   "none" | "log" | "sigmoid"
    elo_mov_c: float = 10.0                  # A5   c in f(|m|) = log(1 + |m|/c)
    elo_mov_alpha: float = 0.03              # A5   alpha in A1 = sigmoid(alpha * m)
    elo_mode: str = "broadcast"              # A6   "broadcast" (pre-game rating of the target match) | "per_step"
    venue_mode: str = "step"                 # A7   "step" (venue of each past game) | "target" (venue of the upcoming game)
    venue_min_games: int = 3                 # A7   fewer games at the venue -> 0.5
    disposal_baseline: float = 450.0         # §2.3  "disposals - 450 (baseline)"
    score_baseline: float = 80.0             # §2.2.4 "score_avg_3 - 80 baseline"
    append_static_elo: bool = False          # A8   §3.1.4 ablation: (R1, R2, dR, p_elo) appended to z
    extra: tuple = ()                        #      names from EXTRA_STATS to add, or ("auto",)
    lookahead: tuple = ()                    #      FORENSIC ONLY - deliberate look-ahead, see LOOKAHEAD_MODES


@dataclass(frozen=True)
class SplitConfig:
    method: str = "random"                   # A9   "random" (§2.4) | "chronological" | "walk_forward"
    test_fraction: float = 0.10              # §2.4
    val_fraction: float = 0.20               # §2.4  of the non-test remainder
    val_mode: str = "auto"                   #      "auto": random for method=random, else "tail" (latest games)
    seed: int = 42
    repeats: int = 3                         #      random: re-split + re-fit; chronological: re-fit; ignored for walk_forward
    wf_test_seasons: tuple = (2021, 2022, 2023, 2024, 2025)


@dataclass(frozen=True)
class ModelConfig:                           # §3.1
    gru_units: int = 64                      # per direction
    lstm_units: int = 96                     # per direction
    rnn_dropout: float = 0.3
    rnn_recurrent_dropout: float = 0.2       # NB: any value > 0 disables the cuDNN kernels (slow on GPU)
    num_heads: int = 8
    key_dim: int = 32
    attention_dropout: float = 0.0           # not stated in the paper
    mlp_units: tuple = (256, 128, 64)
    mlp_dropout: tuple = (0.4, 0.3, 0.2)


@dataclass(frozen=True)
class TrainConfig:                           # §3.1.5
    learning_rate: float = 1e-3
    clipnorm: float = 1.0
    batch_size: int = 32
    epochs: int = 200
    patience: int = 25
    reduce_lr: bool = True                   # A10
    reduce_lr_factor: float = 0.5
    reduce_lr_patience: int = 10
    min_lr: float = 1e-5
    loss: str = "bce"                        # "bce" | "focal" (ablation)
    class_weight: bool = False               # ablation
    seed: int = 42
    verbose: int = 0


@dataclass(frozen=True)
class EvalConfig:
    threshold: float = 0.5                   # §3.1.5
    coinflip_share: float = 0.16             # A11
    confidence_bands: tuple = (0.10, 0.20, 0.35)   # A11  |p-0.5| cut points: coin flip / slightly / moderately / highly
    shap_instances: int = 200                # A12
    shap_background: int = 16


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


# Deliberate look-ahead switches. They exist ONLY to test hypotheses about how the published numbers could
# arise; any run that uses one is labelled as such and must never be used to forecast.
LOOKAHEAD_MODES = {
    "elo_post_game": "the 'current ELO' feature is read AFTER the target match has updated the ratings",
    "venue_global": "venue win-rates come from one table built on the whole file (future games and the target match included)",
    "rows_as_fixtures": "each row of the two-rows-per-match results file is treated as its own fixture and histories are "
                        "appended after every row, so the mirrored row's sequence already ends with the match being predicted",
}


def _coerce(text: str, current: Any) -> Any:
    """Parse a --set value using the type of the field's current value."""
    if isinstance(current, bool):
        if text.lower() in ("true", "1", "yes"):
            return True
        if text.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"expected a boolean, got {text!r}")
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    if isinstance(current, tuple):
        items = [s for s in text.split(",") if s != ""]

        def one(s: str) -> Any:
            for cast in (int, float):
                try:
                    return cast(s)
                except ValueError:
                    pass
            return s
        return tuple(one(s) for s in items)
    return text


def cfg_set(cfg: Config, path: str, value: Any) -> Config:
    """Return a copy of cfg with `section.field` replaced (strings are coerced to the field's type)."""
    section, _, name = path.partition(".")
    sub = getattr(cfg, section)
    if not hasattr(sub, name):
        raise KeyError(f"unknown config field {path!r}")
    current = getattr(sub, name)
    if isinstance(value, str) and not isinstance(current, str):
        value = _coerce(value, current)
    if isinstance(current, tuple) and isinstance(value, list):
        value = tuple(value)
    return replace(cfg, **{section: replace(sub, **{name: value})})


def cfg_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def cfg_from_dict(d: dict) -> Config:
    cfg = Config()
    for section, values in d.items():
        for name, value in values.items():
            cfg = cfg_set(cfg, f"{section}.{name}", tuple(value) if isinstance(value, list) else value)
    return cfg


# =============================================================================
# 2. FEATURE REGISTRY
# =============================================================================
# Source columns -> canonical names.
RESULT_COLUMNS = {"Match_id": "match_id", "Date": "date", "Season": "season", "Team": "team", "Opposition_Team": "opponent",
                  "Venue": "venue", "IsHome": "is_home", "Goals": "goals", "Behinds": "behinds", "Points": "score",
                  "Opposition_Points": "opp_score"}
STAT_COLUMNS = {"All_D": "disposals", "All_M": "marks", "All_T": "tackles", "All_I50": "inside_50s", "All_CP": "contested_possessions"}


@dataclass(frozen=True)
class ExtraStat:
    """A per-team, per-match column you have added to one of the CSVs.

    kind="history"  the value only exists once the match has been played (clearances, hit-outs, ...). The model sees
                    it through the team's PAST games: one raw per-step feature plus one rolling mean per window.
    kind="pregame"  the value is known before the bounce (days of rest, travel, bookmaker line, ...). The value of the
                    UPCOMING match is broadcast across the sequence. Declaring a post-match quantity as "pregame"
                    leaks the result - `audit --leak-check` cannot detect that for you, because it is by declaration.
    """
    name: str                 # feature name used in reports
    column: str               # column header in the CSV
    source: str = "stats"     # "stats" (LSTM_FTG_Team_Stat_Agg.csv) | "results" (LSTM_PRD_GAME_RESULTS.csv)
    group: str = G_EXTRA      # aggregate used by the explainers (one of the Table-1 groups, or "Extra")
    kind: str = "history"
    raw: bool = True
    rolling: tuple = (3,)


# >>> ADD NEW FEATURES HERE, then run with  --extra <name> [<name> ...]   (or --extra auto) <<<
EXTRA_STATS: tuple = (
    # ExtraStat("clearances", "All_CL", group=G_CONTEST, rolling=(3, 5)),
    # ExtraStat("hit_outs", "All_HO", group=G_CONTEST),
    # ExtraStat("rest_days", "Rest_Days", source="results", kind="pregame", group=G_CONTEXT, rolling=()),
)


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    column: str = ""          # key in the per-row feature store (defaults to name)
    mode: str = "step"        # "step": value at each past game | "target": value for the upcoming match | "position"

    @property
    def key(self) -> str:
        return self.column or self.name


ROLL3 = (("score", G_SCORE), ("goals", G_SCORE), ("disposals", G_BALL), ("marks", G_BALL), ("tackles", G_CONTEST),
         ("inside_50s", G_FORWARD), ("contested_possessions", G_CONTEST), ("goal_accuracy", G_SCORE))
ROLL5 = (("score", G_SCORE), ("goals", G_SCORE), ("disposals", G_BALL), ("tackles", G_CONTEST), ("goal_accuracy", G_SCORE))


def build_feature_list(fc: FeatureConfig, extras: Sequence[ExtraStat]) -> list:
    """The paper's 38 per-step features (§2.3 order, Table-1 groups) followed by any extras."""
    elo_col = "elo_post" if "elo_post_game" in fc.lookahead else "elo_pre"
    elo_mode = "target" if (fc.elo_mode == "broadcast" or "elo_post_game" in fc.lookahead) else "step"
    venue_col = "venue_global" if "venue_global" in fc.lookahead else "venue_asof"
    feats = [
        # Core (8)
        Feature("score", G_SCORE), Feature("opp_score", G_SCORE), Feature("margin", G_SCORE), Feature("win", G_CONTEXT),
        Feature("goals", G_SCORE), Feature("behinds", G_SCORE), Feature("goal_accuracy", G_SCORE),
        Feature("score_minus_opp", G_SCORE, column="margin"),
        # Team stats (6)
        Feature("disposals", G_BALL), Feature("marks", G_BALL), Feature("tackles", G_CONTEST), Feature("inside_50s", G_FORWARD),
        Feature("contested_possessions", G_CONTEST), Feature("disposals_rel", G_BALL),
        # Rolling, 3-game (9)
        *[Feature(f"{s}_avg_3", g) for s, g in ROLL3], Feature("score_avg_3_delta", G_SCORE),
        # Rolling, 5-game (6)
        *[Feature(f"{s}_avg_5", g) for s, g in ROLL5], Feature("score_avg_5_trend", G_SCORE),
        # Momentum (4)
        Feature("win_streak", G_FORM), Feature("form_5", G_FORM), Feature("score_momentum", G_SCORE), Feature("consistency", G_FORM),
        # Advanced (3)
        Feature("elo", G_STRENGTH, column=elo_col, mode=elo_mode),
        Feature("elo_rel", G_STRENGTH, column=elo_col + "_rel", mode=elo_mode),
        Feature("venue_advantage", G_CONTEXT, column=venue_col, mode=fc.venue_mode),
        # Context (2)
        Feature("year_rel", G_CONTEXT), Feature("seq_position", G_CONTEXT, mode="position"),
    ]
    assert len(feats) == 38, len(feats)
    for e in extras:
        mode = "target" if e.kind == "pregame" else "step"
        if e.raw:
            feats.append(Feature(e.name, e.group, mode=mode))
        if e.kind == "history":
            feats += [Feature(f"{e.name}_avg_{w}", e.group) for w in e.rolling]
    return feats


# =============================================================================
# 3. LOADING + QUALITY CHECKS  (Polars for the tabular work)
# =============================================================================
def _require(module: str):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(f"This step needs the '{module}' package:  pip install {module}") from exc


@dataclass
class TeamGames:
    """One row per team per match, chronological; rows 2i / 2i+1 are the home / away side of match i."""
    match_id: np.ndarray
    date: np.ndarray          # datetime64[D]
    season: np.ndarray
    team: np.ndarray
    opponent: np.ndarray
    venue: np.ndarray
    is_home: np.ndarray
    cols: dict                # canonical name -> float64 array (scores, stats, extras)
    extras: tuple = ()        # ExtraStat specs that were loaded
    notes: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.match_id)


def resolve_extras(names: Sequence[str], stats_header: Sequence[str]) -> tuple:
    """Turn --extra names into ExtraStat specs.  "auto" = every additional column of the statistics CSV."""
    registry = {e.name: e for e in EXTRA_STATS}
    out, base = [], {"Match_id", "Date", "Team", *STAT_COLUMNS}
    for name in names:
        if name == "auto":
            by_column = {e.column: e for e in EXTRA_STATS if e.source == "stats"}      # registered spec wins
            out += [by_column.get(col) or ExtraStat(col.lower(), col, rolling=(3, 5)) for col in stats_header if col not in base]
        elif name in registry:
            out.append(registry[name])
        else:
            raise SystemExit(f"--extra {name!r} is not in EXTRA_STATS (registered: {sorted(registry) or 'none'})")
    seen, uniq = set(), []
    for e in out:
        if e.name not in seen:
            uniq.append(e)
            seen.add(e.name)
    return tuple(uniq)


def load_team_games(dc: DataConfig, extra_names: Sequence[str] = ()) -> TeamGames:
    """Read both CSVs, validate their structure, join them and return chronological team-game rows."""
    pl = _require("polars")
    res = pl.read_csv(dc.results_csv, null_values=["NA", "NaN"], infer_schema_length=None)
    sts = pl.read_csv(dc.stats_csv, null_values=["NA", "NaN"], infer_schema_length=None)
    extras = resolve_extras(extra_names, sts.columns)
    for path, frame, need in ((dc.results_csv, res, [*RESULT_COLUMNS, *[e.column for e in extras if e.source == "results"]]),
                              (dc.stats_csv, sts, ["Match_id", "Team", *STAT_COLUMNS, *[e.column for e in extras if e.source == "stats"]])):
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {missing}")
    notes: list = []
    text = pl.String if hasattr(pl, "String") else getattr(pl, "Utf8")

    res = res.select([
        pl.col("Match_id").cast(pl.Int64).alias("match_id"),
        pl.col("Date").cast(text).str.strptime(pl.Date, "%Y-%m-%d").alias("date"),
        pl.col("Season").cast(pl.Int64).alias("season"),
        pl.col("Team").cast(text).alias("team"),
        pl.col("Opposition_Team").cast(text).alias("opponent"),
        pl.col("Venue").cast(text).alias("venue"),
        # R writes TRUE/FALSE, pandas True/False, Polars true/false - accept all of them.
        pl.col("IsHome").cast(text).str.to_lowercase().is_in(["true", "t", "1", "yes"]).alias("is_home"),
        *[pl.col(src).cast(pl.Float64).alias(dst) for src, dst in RESULT_COLUMNS.items() if dst in ("goals", "behinds", "score", "opp_score")],
        *[pl.col(e.column).cast(pl.Float64).alias(e.name) for e in extras if e.source == "results"],
    ])
    sts = sts.select([
        pl.col("Match_id").cast(pl.Int64).alias("match_id"),
        pl.col("Team").cast(text).alias("team"),
        *[pl.col(src).cast(pl.Float64).alias(dst) for src, dst in STAT_COLUMNS.items()],
        *[pl.col(e.column).cast(pl.Float64).alias(e.name) for e in extras if e.source == "stats"],
    ])

    # ---- structural checks --------------------------------------------------
    n_unmatched = sts.filter(pl.col("match_id").is_null()).height
    if n_unmatched:      # the R left-join leaves Match_id = NA when team names do not line up
        notes.append(f"{n_unmatched} stat rows have no Match_id (team-name mismatch in the R join?) and were dropped")
        sts = sts.filter(pl.col("match_id").is_not_null())
    for label, frame in (("results", res), ("stats", sts)):
        n_dup = int(frame.select(["match_id", "team"]).is_duplicated().sum())
        if n_dup:
            raise SystemExit(f"{label} CSV: {n_dup} rows share a (Match_id, Team) key - fix the extract before modelling")
    pairs = res.group_by("match_id").agg([pl.col("team").count().alias("n"), pl.col("is_home").cast(pl.Int64).sum().alias("n_home")])
    bad = pairs.filter((pl.col("n") != 2) | (pl.col("n_home") != 1)).height
    if bad:
        raise SystemExit(f"results CSV: {bad} matches do not have exactly one home and one away row")

    tg = res.join(sts, on=["match_id", "team"], how="left")
    tg = tg.sort(["date", "match_id", "is_home"], descending=[False, False, True])

    numeric = ["goals", "behinds", "score", "opp_score", *STAT_COLUMNS.values(), *[e.name for e in extras]]
    table = TeamGames(
        match_id=tg["match_id"].to_numpy().astype(np.int64),
        date=np.array(tg["date"].to_list(), dtype="datetime64[D]"),
        season=tg["season"].to_numpy().astype(np.int64),
        team=np.array(tg["team"].to_list(), dtype=object),
        opponent=np.array(tg["opponent"].to_list(), dtype=object),
        venue=np.array(tg["venue"].to_list(), dtype=object),
        is_home=tg["is_home"].to_numpy().astype(bool),
        cols={c: tg[c].to_numpy().astype(np.float64) for c in numeric},
        extras=extras, notes=notes)
    return validate_and_repair(table, dc)


def validate_and_repair(tb: TeamGames, dc: DataConfig) -> TeamGames:
    """Row-layout assertions plus the two repairs the supplied extract needs (NumPy; unit-tested)."""
    n = len(tb)
    home, away = np.arange(0, n, 2), np.arange(1, n, 2)
    c = tb.cols
    ok = (n % 2 == 0 and tb.is_home[home].all() and not tb.is_home[away].any()
          and (tb.match_id[home] == tb.match_id[away]).all()
          and (tb.team[home] == tb.opponent[away]).all() and (tb.team[away] == tb.opponent[home]).all()
          and (c["score"][home] == c["opp_score"][away]).all() and (c["score"][away] == c["opp_score"][home]).all())
    if not ok:
        raise SystemExit("results CSV: home/away rows of a match disagree with each other (teams or scores)")
    if not (np.diff(tb.date[home].astype("int64")) >= 0).all():
        raise SystemExit("internal error: matches are not in chronological order")
    if not (c["score"] == 6 * c["goals"] + c["behinds"]).all():
        tb.notes.append("some rows have Points != 6*Goals + Behinds")

    stat_names = [*STAT_COLUMNS.values(), *[e.name for e in tb.extras]]
    # (1) missing statistics -> season median (keeps the row usable; reported)
    for s in stat_names:
        miss = np.isnan(c[s])
        if miss.any():
            for season in np.unique(tb.season[miss]):
                m = tb.season == season
                c[s][m & miss] = np.nanmedian(c[s][m]) if (~miss & m).any() else np.nanmedian(c[s])
            tb.notes.append(f"{int(miss.sum())} missing values of '{s}' filled with the season median")
    # (2) double-counted matches: every base stat of BOTH teams >= ratio x the season median
    base = list(STAT_COLUMNS.values())
    ratio = np.full(n, np.inf)
    for season in np.unique(tb.season):
        m = tb.season == season
        for s in base:
            ratio[m] = np.minimum(ratio[m], c[s][m] / max(np.median(c[s][m]), 1e-9))
    doubled = (ratio[home] >= dc.doubled_ratio) & (ratio[away] >= dc.doubled_ratio)
    if doubled.any():
        rows = np.repeat(doubled, 2)
        ids = ", ".join(f"{mid} ({d}, {a} v {b})" for mid, d, a, b in
                        zip(tb.match_id[home][doubled], tb.date[home][doubled], tb.team[home][doubled], tb.team[away][doubled]))
        if dc.fix_doubled_stats == "halve":
            for s in base:
                c[s][rows] = c[s][rows] / 2.0
            tb.notes.append(f"team stats look double-counted and were halved for match(es): {ids}")
        else:
            tb.notes.append(f"team stats look double-counted (left as is) for match(es): {ids}")
    return tb


# =============================================================================
# 4. FEATURE ENGINEERING  (NumPy; chronological state machines, §2.2)
# =============================================================================
def _window_mean(x: np.ndarray, w: int, inclusive: bool) -> tuple:
    """Mean of the last `w` values before (or up to and including) each position; short windows use what exists."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    hi = np.arange(n) + (1 if inclusive else 0)
    lo = np.maximum(hi - w, 0)
    cnt = hi - lo
    return (cs[hi] - cs[lo]) / np.maximum(cnt, 1), cnt


def _window_std(x: np.ndarray, w: int, inclusive: bool) -> np.ndarray:
    m1, cnt = _window_mean(x, w, inclusive)
    m2, _ = _window_mean(x * x, w, inclusive)
    return np.where(cnt >= 2, np.sqrt(np.clip(m2 - m1 * m1, 0.0, None)), 0.0)


def _window_slope(x: np.ndarray, w: int, inclusive: bool) -> np.ndarray:
    """Least-squares slope through the last `w` values (0 when fewer than two exist)."""
    out = np.zeros(len(x))
    for j in range(len(x)):
        hi = j + 1 if inclusive else j
        lo = max(hi - w, 0)
        k = hi - lo
        if k >= 2:
            t = np.arange(k) - (k - 1) / 2.0
            seg = x[lo:hi]
            out[j] = float((t * (seg - seg.mean())).sum() / (t * t).sum())
    return out


def compute_elo(tb: TeamGames, fc: FeatureConfig) -> tuple:
    """§2.2.1 - sequential Elo. Returns (rating before each row's match, rating after it)."""
    n = len(tb)
    score = tb.cols["score"]
    pre, post, rating = np.zeros(n), np.zeros(n), {}
    for h in range(0, n, 2):
        a = h + 1
        r1, r2 = rating.get(tb.team[h], fc.elo_init), rating.get(tb.team[a], fc.elo_init)
        e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        m = score[h] - score[a]
        a1 = 1.0 if m > 0 else (0.5 if m == 0 else 0.0)
        step = fc.elo_k
        if fc.elo_mov == "log":            # K * f(|m|),  f = log(1 + |m|/c)
            step = fc.elo_k * math.log(1.0 + abs(m) / fc.elo_mov_c)
        elif fc.elo_mov == "sigmoid":      # A1 <- sigmoid(alpha * m)
            a1 = 1.0 / (1.0 + math.exp(-fc.elo_mov_alpha * m))
        elif fc.elo_mov != "none":
            raise ValueError(f"elo_mov={fc.elo_mov!r}")
        delta = step * (a1 - e1)
        pre[h], pre[a] = r1, r2
        post[h], post[a] = r1 + delta, r2 - delta
        rating[tb.team[h]], rating[tb.team[a]] = post[h], post[a]
    return pre, post


def compute_venue(tb: TeamGames, win: np.ndarray, min_games: int) -> tuple:
    """§2.2.2 - a team's win-rate at a venue. `asof` uses only earlier games; `glob` uses the whole file (look-ahead)."""
    n = len(tb)
    rec, asof = {}, np.full(n, 0.5)
    for r in range(n):
        key = (tb.team[r], tb.venue[r])
        wins, games = rec.get(key, (0.0, 0))
        if games >= min_games:
            asof[r] = wins / games
        rec[key] = (wins + win[r], games + 1)
    glob = np.full(n, 0.5)
    for r in range(n):
        wins, games = rec[(tb.team[r], tb.venue[r])]
        if games >= min_games:
            glob[r] = wins / games
    return asof, glob


def compute_row_features(tb: TeamGames, fc: FeatureConfig) -> tuple:
    """Every per-row quantity the sequences are built from.

    Returns (store, team_rows): store[name][r] describes team-game row r; team_rows[team] lists that team's rows
    in chronological order.
    """
    c, n = tb.cols, len(tb)
    inclusive = {"prior": False, "inclusive": True}[fc.window_alignment]
    f: dict = {}
    f["score"], f["opp_score"] = c["score"], c["opp_score"]
    f["margin"] = c["score"] - c["opp_score"]
    f["win"] = (f["margin"] > 0).astype(np.float64)                 # draws are not wins (y = 1[S1 > S2])
    f["goals"], f["behinds"] = c["goals"], c["behinds"]
    shots = c["goals"] + c["behinds"]
    f["goal_accuracy"] = np.where(shots > 0, c["goals"] / np.maximum(shots, 1.0), 0.0)
    for s in STAT_COLUMNS.values():
        f[s] = c[s]
    f["disposals_rel"] = c["disposals"] - fc.disposal_baseline
    f["year_rel"] = tb.season.astype(np.float64) - 2000.0
    for e in tb.extras:
        f[e.name] = c[e.name]

    rolling = [(s, 3) for s, _ in ROLL3] + [(s, 5) for s, _ in ROLL5]
    rolling += [(e.name, w) for e in tb.extras if e.kind == "history" for w in e.rolling]
    for s, w in rolling:
        f[f"{s}_avg_{w}"] = np.zeros(n)
    for name in ("win_streak", "form_5", "score_momentum", "consistency"):
        f[name] = np.zeros(n)

    team_rows = {team: np.flatnonzero(tb.team == team) for team in sorted(set(tb.team))}
    for rows in team_rows.values():
        for s, w in rolling:
            x = f[s][rows]
            mean, cnt = _window_mean(x, w, inclusive)
            f[f"{s}_avg_{w}"][rows] = np.where(cnt > 0, mean, x)       # very first game of a team: own value
        win = f["win"][rows]
        after, run = np.zeros(len(rows)), 0
        for j, w_j in enumerate(win):                                  # signed streak after each game
            run = (run + 1 if run > 0 else 1) if w_j else (run - 1 if run < 0 else -1)
            after[j] = run
        f["win_streak"][rows] = after if inclusive else np.concatenate([[0.0], after[:-1]])
        mean, cnt = _window_mean(win, 5, inclusive)
        f["form_5"][rows] = np.where(cnt > 0, mean, 0.5)
        f["score_momentum"][rows] = _window_slope(f["score"][rows], 3, inclusive)
        f["consistency"][rows] = _window_std(f["score"][rows], 5, inclusive)
    f["score_avg_3_delta"] = f["score_avg_3"] - fc.score_baseline
    f["score_avg_5_trend"] = f["score_avg_5"] - f["score_avg_3"]

    f["elo_pre"], f["elo_post"] = compute_elo(tb, fc)
    f["elo_pre_rel"], f["elo_post_rel"] = f["elo_pre"] - fc.elo_init, f["elo_post"] - fc.elo_init
    f["venue_asof"], f["venue_global"] = compute_venue(tb, f["win"], fc.venue_min_games)
    return f, team_rows


# =============================================================================
# 5. SEQUENCES + DATASET  (§2.3)
# =============================================================================
@dataclass
class Dataset:
    x1: np.ndarray            # (N, L, d) raw Team-1 sequences, oldest -> newest, zero rows where padded
    x2: np.ndarray
    m1: np.ndarray            # (N, L) True where the step is a real game
    m2: np.ndarray
    static: np.ndarray        # (N, s) pre-game covariates appended to z (s = 0 unless append_static_elo)
    y: np.ndarray             # 1 if Team 1 won
    meta: dict                # match_id, date, season, team1, team2, venue, margin, elo1, elo2, role, leaked
    features: list
    static_names: list

    def __len__(self) -> int:
        return len(self.y)

    @property
    def groups(self) -> list:
        seen: list = []
        for f in self.features:
            if f.group not in seen:
                seen.append(f.group)
        return seen


def _row_sequences(store: dict, feats: Sequence[Feature], hist: np.ndarray) -> tuple:
    """Stack the per-step features of the rows listed in `hist` (R, L; -1 = padding)."""
    valid = hist >= 0
    safe = np.where(valid, hist, 0)
    n_rows, seq_len = hist.shape
    x = np.zeros((n_rows, seq_len, len(feats)), dtype=np.float32)
    for k, feat in enumerate(feats):
        if feat.mode == "position":                     # relative position i/L
            x[:, :, k] = (np.arange(1, seq_len + 1) / seq_len)[None, :] * valid
        elif feat.mode == "target":                     # value for the upcoming match, broadcast over the steps
            x[:, :, k] = store[feat.key][:, None] * valid
        else:                                           # value at each past game
            x[:, :, k] = np.where(valid, store[feat.key][safe], 0.0)
    return x, valid


def _hash_uniform(ids: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """Deterministic U[0,1) per id (splitmix64) - split membership depends only on (seed, match_id)."""
    with np.errstate(over="ignore"):
        x = ids.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(salt) * np.uint64(0xD1B54A32D192ED03)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def build_dataset(tb: TeamGames, cfg: Config) -> Dataset:
    """One sample per eligible match: (X1, X2, y) with X_k the team's last L games before the match."""
    fc, dc = cfg.features, cfg.data
    unknown = set(fc.lookahead) - set(LOOKAHEAD_MODES)
    if unknown:
        raise ValueError(f"unknown lookahead mode(s) {sorted(unknown)}; choose from {sorted(LOOKAHEAD_MODES)}")
    if not 1 <= fc.min_history <= fc.seq_len:
        raise ValueError("features.min_history must be between 1 and features.seq_len")
    store, team_rows = compute_row_features(tb, fc)
    feats = build_feature_list(fc, tb.extras)
    n, seq_len = len(tb), fc.seq_len

    hist = np.full((n, seq_len), -1, dtype=np.int64)        # the L rows before each row (left-padded)
    hist_incl = np.full((n, seq_len), -1, dtype=np.int64)   # ... ending WITH the row itself (forensic use only)
    n_prior = np.zeros(n, dtype=np.int64)
    for rows in team_rows.values():
        n_prior[rows] = np.arange(len(rows))
        for j, r in enumerate(rows):
            k = min(j, seq_len)
            if k:
                hist[r, seq_len - k:] = rows[j - k:j]
            k = min(j + 1, seq_len)
            hist_incl[r, seq_len - k:] = rows[j + 1 - k:j + 1]
    x_rows, valid = _row_sequences(store, feats, hist)

    home = np.arange(0, n, 2)
    away = home + 1
    season = tb.season[home]
    in_sample = (season >= dc.sample_start_season) & (season <= dc.sample_end_season)
    forward = np.isin(season, np.asarray(dc.forward_seasons, dtype=np.int64))
    keep = (n_prior[home] >= fc.min_history) & (n_prior[away] >= fc.min_history) & (in_sample | forward)
    home, away, forward = home[keep], away[keep], forward[keep]

    if fc.team1 == "home":
        swap = np.zeros(len(home), dtype=bool)
    elif fc.team1 == "away":
        swap = np.ones(len(home), dtype=bool)
    elif fc.team1 == "random":
        swap = _hash_uniform(tb.match_id[home], 0, 99) < 0.5
    else:
        raise ValueError(f"features.team1={fc.team1!r}")
    r1, r2 = np.where(swap, away, home), np.where(swap, home, away)

    role = np.where(forward, "forward", "sample").astype(object)
    if dc.case_study:
        date, t1, t2 = dc.case_study
        hit = (tb.date[r1] == np.datetime64(date)) & (((tb.team[r1] == t1) & (tb.team[r2] == t2)) | ((tb.team[r1] == t2) & (tb.team[r2] == t1)))
        flip = hit & (tb.team[r1] != t1)                     # present the case study as (team1, team2) of the config
        r1, r2 = np.where(flip, r2, r1), np.where(flip, r1, r2)
        role[hit] = "case"

    def assemble(ra: np.ndarray, rb: np.ndarray, xa: np.ndarray, xb: np.ndarray, va: np.ndarray, vb: np.ndarray, roles, leaked: bool) -> dict:
        margin = store["score"][ra] - store["score"][rb]
        elo_a, elo_b = store["elo_pre"][ra], store["elo_pre"][rb]
        p_elo = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
        static = np.stack([elo_a, elo_b, elo_a - elo_b, p_elo], axis=1) if fc.append_static_elo else np.zeros((len(ra), 0))
        return dict(x1=xa, x2=xb, m1=va, m2=vb, static=static.astype(np.float32), y=(margin > 0).astype(np.int8),
                    match_id=tb.match_id[ra], date=tb.date[ra], season=tb.season[ra], team1=tb.team[ra], team2=tb.team[rb],
                    venue=tb.venue[ra], margin=margin, elo1=elo_a, elo2=elo_b, role=np.asarray(roles, dtype=object),
                    leaked=np.full(len(ra), leaked))

    parts = [assemble(r1, r2, x_rows[r1], x_rows[r2], valid[r1], valid[r2], role, False)]
    if "rows_as_fixtures" in fc.lookahead:
        # FORENSIC: the mirrored row of every in-sample match, with sequences that already contain the match itself.
        x_incl, v_incl = _row_sequences(store, feats, hist_incl)
        sel = role == "sample"
        parts.append(assemble(r2[sel], r1[sel], x_incl[r2[sel]], x_incl[r1[sel]], v_incl[r2[sel]], v_incl[r1[sel]], role[sel], True))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    meta = {k: cat[k] for k in ("match_id", "date", "season", "team1", "team2", "venue", "margin", "elo1", "elo2", "role", "leaked")}
    return Dataset(cat["x1"], cat["x2"], cat["m1"], cat["m2"], cat["static"], cat["y"], meta, feats,
                   ["elo_team1", "elo_team2", "elo_diff", "p_elo"] if fc.append_static_elo else [])


# =============================================================================
# 6. SPLITS (§2.4), ROBUST SCALING, BATCHES
# =============================================================================
@dataclass
class Fold:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    seed: int                 # seed for model initialisation


def make_folds(ds: Dataset, sc: SplitConfig, model_seed: int) -> list:
    """Train/val/test index sets. Membership is decided per MATCH, so every row of a match travels together."""
    ids, dates, season = ds.meta["match_id"], ds.meta["date"], ds.meta["season"]
    pool = np.flatnonzero(ds.meta["role"] == "sample")
    val_mode = sc.val_mode if sc.val_mode != "auto" else ("random" if sc.method == "random" else "tail")

    def chrono_ids(idx: np.ndarray) -> np.ndarray:           # unique match ids, oldest first
        order = idx[np.lexsort((ids[idx], dates[idx]))]
        _, first = np.unique(ids[order], return_index=True)
        return ids[order][np.sort(first)]

    def carve_val(rest: np.ndarray, seed: int) -> tuple:
        if val_mode == "random":
            is_val = _hash_uniform(ids[rest], seed, 2) < sc.val_fraction
        else:                                                # "tail": the most recent matches
            u = chrono_ids(rest)
            is_val = np.isin(ids[rest], u[len(u) - int(math.ceil(sc.val_fraction * len(u))):])
        return rest[~is_val], rest[is_val]

    folds = []
    if sc.method == "random":                                # §2.4, repeated with different seeds
        for k in range(sc.repeats):
            seed = sc.seed + k
            is_test = _hash_uniform(ids[pool], seed, 1) < sc.test_fraction
            train, val = carve_val(pool[~is_test], seed)
            folds.append(Fold(f"random#{seed}", train, val, pool[is_test], model_seed + k))
    elif sc.method == "chronological":                       # latest games are the test set
        u = chrono_ids(pool)
        is_test = np.isin(ids[pool], u[len(u) - int(math.ceil(sc.test_fraction * len(u))):])
        for k in range(sc.repeats):
            train, val = carve_val(pool[~is_test], sc.seed + k)
            folds.append(Fold(f"chronological#{k}", train, val, pool[is_test], model_seed + k))
    elif sc.method == "walk_forward":                        # sequential CV: fit on seasons < S, test on season S
        for s in sc.wf_test_seasons:
            test, rest = pool[season[pool] == s], pool[season[pool] < s]
            if len(test) and len(rest):
                train, val = carve_val(rest, sc.seed)
                folds.append(Fold(f"walk_forward_{s}", train, val, test, model_seed))
    else:
        raise ValueError(f"split.method={sc.method!r}")
    if not folds or any(min(len(f.train), len(f.val), len(f.test)) == 0 for f in folds):
        raise ValueError("a split came out empty - check the season range, fractions and wf_test_seasons")
    return folds


@dataclass
class Scaler:
    """Robust scaler (§2.4): (x - median) / IQR, fitted on the training rows of both teams."""
    center: np.ndarray
    scale: np.ndarray
    s_center: np.ndarray
    s_scale: np.ndarray


def _median_iqr(rows: np.ndarray) -> tuple:
    if rows.shape[1] == 0:
        return np.zeros(0, np.float32), np.ones(0, np.float32)
    q1, med, q3 = np.percentile(rows, [25, 50, 75], axis=0)
    iqr = q3 - q1
    iqr[iqr == 0] = 1.0
    return med.astype(np.float32), iqr.astype(np.float32)


def fit_scaler(ds: Dataset, train: np.ndarray) -> Scaler:
    steps = np.concatenate([ds.x1[train][ds.m1[train]], ds.x2[train][ds.m2[train]]], axis=0)   # real steps only
    return Scaler(*_median_iqr(steps), *_median_iqr(ds.static[train]))


@dataclass
class Batch:
    x1: np.ndarray
    x2: np.ndarray
    m1: np.ndarray
    m2: np.ndarray
    static: np.ndarray
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def make_batch(ds: Dataset, sc: Scaler, idx: np.ndarray, mirror: bool = False) -> Batch:
    """Scaled model inputs for the rows in idx. Padded steps stay exactly 0 (that is what the mask keys on)."""
    def seq(x: np.ndarray, m: np.ndarray) -> np.ndarray:
        return ((x - sc.center) / sc.scale * m[..., None]).astype(np.float32)

    x1, x2, m1, m2 = seq(ds.x1[idx], ds.m1[idx]), seq(ds.x2[idx], ds.m2[idx]), ds.m1[idx], ds.m2[idx]
    raw = ds.static[idx]
    static = ((raw - sc.s_center) / sc.s_scale).astype(np.float32)
    y = ds.y[idx].astype(np.int8)
    if mirror:                                               # swapped copy: Team 2 becomes Team 1
        if raw.shape[1] == 4:                                # (R1, R2, dR, p) -> (R2, R1, -dR, 1-p)
            raw_m = np.stack([raw[:, 1], raw[:, 0], -raw[:, 2], 1.0 - raw[:, 3]], axis=1)
        else:
            raw_m = raw
        static_m = ((raw_m - sc.s_center) / sc.s_scale).astype(np.float32)
        y_m = (ds.meta["margin"][idx] < 0).astype(np.int8)
        x1, x2 = np.concatenate([x1, x2]), np.concatenate([x2, x1])
        m1, m2 = np.concatenate([m1, m2]), np.concatenate([m2, m1])
        static, y = np.concatenate([static, static_m]), np.concatenate([y, y_m])
    return Batch(x1, x2, m1, m2, static, y)


# =============================================================================
# 7. METRICS  (§4)
# =============================================================================
def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC via the rank-sum identity (ties get average ranks)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    _, inv, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = np.empty(len(p))
    ranks[order] = ((ends - counts + 1 + ends) / 2.0)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate(y: np.ndarray, p: np.ndarray, ec: EvalConfig) -> dict:
    """Accuracy, AUC, log-loss, Brier, calibration error and both readings of 'coin-flip adjusted' accuracy (A11)."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    n = len(y)
    if n == 0:
        return {"n": 0}
    correct = (p > ec.threshold).astype(int) == y
    conf = np.abs(p - 0.5)

    def acc(mask_or_idx) -> float:
        sel = correct[mask_or_idx]
        return float(sel.mean()) if len(sel) else float("nan")

    out = {"n": int(n), "base_rate": float(y.mean()), "accuracy": float(correct.mean()), "auc": auc_score(y, p),
           "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "brier": float(np.mean((p - y) ** 2))}
    # (a) share-matched: set aside the `coinflip_share` least confident tips, score the rest
    order = np.argsort(conf, kind="mergesort")
    n_cf = int(round(ec.coinflip_share * n))
    out["adjusted_accuracy"], out["coinflip_accuracy"] = acc(order[n_cf:]), acc(order[:n_cf])
    # (b) fixed confidence bands
    b1, b2, b3 = ec.confidence_bands
    bands = {"coin_flip": conf < b1, "slightly": (conf >= b1) & (conf < b2), "moderately": (conf >= b2) & (conf < b3), "highly": conf >= b3}
    out["bands"] = {k: {"share": float(m.mean()), "accuracy": acc(m)} for k, m in bands.items()}
    out["band_adjusted_accuracy"] = acc(~bands["coin_flip"])
    # expected calibration error, 10 equal-width bins
    which = np.clip((p * 10).astype(int), 0, 9)
    out["ece"] = float(sum((which == b).mean() * abs(p[which == b].mean() - y[which == b].mean()) for b in range(10) if (which == b).any()))
    return out


def anchors(ds: Dataset, idx: np.ndarray) -> dict:
    """Two no-model reference tips on the same games: always Team 1, and the side with the higher pre-game Elo."""
    y = ds.y[idx]
    elo_pick = (ds.meta["elo1"][idx] > ds.meta["elo2"][idx]).astype(int)
    return {"team1_always": float((y == 1).mean()), "higher_elo": float((elo_pick == y).mean()),
            "elo_auc": auc_score(y, ds.meta["elo1"][idx] - ds.meta["elo2"][idx])}


# =============================================================================
# 8. MODELS  (§3)
# =============================================================================
ESTIMATORS = ("paper", "lstm", "logreg", "random_forest", "svm")
_TF_READY = False


def _tf():
    """Import TensorFlow lazily (so `audit` and the scikit-learn estimators work without it)."""
    global _TF_READY
    tf = _require("tensorflow")
    if not _TF_READY:
        _TF_READY = True
        try:
            for gpu in tf.config.list_physical_devices("GPU"):
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as exc:  # pragma: no cover - purely a convenience
            LOG.debug("could not enable GPU memory growth: %s", exc)
    return tf


def _masked_pool_class(tf):
    """[mean | max] over time that ignores padded steps. Only needed when min_history < seq_len (§3.1.1)."""
    class MaskedAvgMaxPool(tf.keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_masking = True

        def call(self, inputs, mask=None):
            if mask is None:
                return tf.concat([tf.reduce_mean(inputs, axis=1), tf.reduce_max(inputs, axis=1)], axis=-1)
            m = tf.cast(mask, inputs.dtype)[:, :, tf.newaxis]
            avg = tf.reduce_sum(inputs * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)
            return tf.concat([avg, tf.reduce_max(inputs - (1.0 - m) * 1e9, axis=1)], axis=-1)

        def compute_mask(self, inputs, mask=None):
            return None                                    # the pooled vector carries no time axis

        def compute_output_shape(self, input_shape):
            return (input_shape[0], 2 * input_shape[-1])

    return MaskedAvgMaxPool


def build_network(kind: str, seq_len: int, n_features: int, n_static: int, mc: ModelConfig, tc: TrainConfig, use_mask: bool):
    """kind="paper": siamese BiGRU -> BiLSTM -> self-attention, cross-attention, avg+max pooling, 3-layer MLP (§3.1).
    kind="lstm":  the plain-LSTM baseline of Fig. 2a (architecture not given in the paper; a single LSTM is used)."""
    tf = _tf()
    keras, kl = tf.keras, tf.keras.layers
    in1 = keras.Input(shape=(seq_len, n_features), name="team1_sequence")
    in2 = keras.Input(shape=(seq_len, n_features), name="team2_sequence")
    inputs = [in1, in2]
    static_in = None
    if n_static:
        static_in = keras.Input(shape=(n_static,), name="static_covariates")
        inputs.append(static_in)
    masking = kl.Masking(mask_value=0.0, name="padding_mask") if use_mask else None

    if kind == "lstm":
        x = kl.Concatenate(axis=-1, name="both_teams")([in1, in2])
        if masking is not None:
            x = masking(x)
        x = kl.LSTM(64, name="lstm")(x)
        x = kl.Dropout(0.3, name="lstm_dropout")(x)
        if static_in is not None:
            x = kl.Concatenate(name="with_static")([x, static_in])
        x = kl.Dense(32, activation="relu", name="fc")(x)
    elif kind == "paper":
        # ---- §3.1.2 per-team encoder; the SAME layer objects encode both teams (siamese, shared weights) ----
        bigru = kl.Bidirectional(kl.GRU(mc.gru_units, return_sequences=True, dropout=mc.rnn_dropout,
                                        recurrent_dropout=mc.rnn_recurrent_dropout), name="bigru")
        norm_gru = kl.LayerNormalization(name="norm_bigru")
        bilstm = kl.Bidirectional(kl.LSTM(mc.lstm_units, return_sequences=True, dropout=mc.rnn_dropout,
                                          recurrent_dropout=mc.rnn_recurrent_dropout), name="bilstm")
        norm_lstm = kl.LayerNormalization(name="norm_bilstm")
        self_att = kl.MultiHeadAttention(num_heads=mc.num_heads, key_dim=mc.key_dim, dropout=mc.attention_dropout, name="self_attention")
        norm_att = kl.LayerNormalization(name="norm_self_attention")

        def encode(x, tag: str):
            if masking is not None:
                x = masking(x)
            h = norm_gru(bigru(x))                                   # H1  (L, 2*gru_units)
            h = norm_lstm(bilstm(h))                                 # H2  (L, 2*lstm_units)
            return norm_att(kl.Add(name=f"res_self_attention_{tag}")([h, self_att(h, h)]))   # H3 = LN(H2 + MHA(H2))

        e1, e2 = encode(in1, "team1"), encode(in2, "team2")
        # ---- §3.1.3 cross-team attention, both directions, independent projections ----
        cross1 = kl.MultiHeadAttention(num_heads=mc.num_heads, key_dim=mc.key_dim, dropout=mc.attention_dropout, name="cross_attention_1")(e1, e2)
        cross2 = kl.MultiHeadAttention(num_heads=mc.num_heads, key_dim=mc.key_dim, dropout=mc.attention_dropout, name="cross_attention_2")(e2, e1)
        t1 = kl.LayerNormalization(name="norm_cross_1")(kl.Add(name="res_cross_1")([e1, cross1]))
        t2 = kl.LayerNormalization(name="norm_cross_2")(kl.Add(name="res_cross_2")([e2, cross2]))
        # ---- §3.1.4 temporal pooling: z = [avg1 | max1 | avg2 | max2] ----
        if use_mask:
            pool = _masked_pool_class(tf)
            pooled = [pool(name="pool_team1")(t1), pool(name="pool_team2")(t2)]
        else:
            pooled = [kl.GlobalAveragePooling1D(name="avg_team1")(t1), kl.GlobalMaxPooling1D(name="max_team1")(t1),
                      kl.GlobalAveragePooling1D(name="avg_team2")(t2), kl.GlobalMaxPooling1D(name="max_team2")(t2)]
        if static_in is not None:                                    # §3.1.4 ablation
            pooled.append(static_in)
        x = kl.Concatenate(name="z")(pooled)
        # ---- prediction head: Dense+ReLU -> BatchNorm -> Dropout (x2), Dense+ReLU -> Dropout, sigmoid ----
        for i, (units, rate) in enumerate(zip(mc.mlp_units, mc.mlp_dropout), start=1):
            x = kl.Dense(units, activation="relu", kernel_initializer="he_normal", name=f"fc{i}")(x)
            if i < len(mc.mlp_units):
                x = kl.BatchNormalization(name=f"bn{i}")(x)
            x = kl.Dropout(rate, name=f"dropout{i}")(x)
    else:
        raise ValueError(f"unknown network kind {kind!r}")

    out = kl.Dense(1, activation="sigmoid", name="p_team1_wins")(x)
    model = keras.Model(inputs=inputs, outputs=out, name=f"afl_{kind}")
    loss = keras.losses.BinaryFocalCrossentropy() if tc.loss == "focal" else "binary_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=tc.learning_rate, clipnorm=tc.clipnorm), loss=loss, metrics=["accuracy"])
    return model


class NetworkEstimator:
    """Keras model + the training recipe of §3.1.5."""

    def __init__(self, cfg: Config, kind: str = "paper"):
        self.cfg, self.kind, self.model = cfg, kind, None

    @staticmethod
    def _inputs(b: Batch) -> list:
        return [b.x1, b.x2] + ([b.static] if b.static.shape[1] else [])

    def fit(self, tr: Batch, va: Batch, seed: int) -> dict:
        tf = _tf()
        keras, tc, fc = tf.keras, self.cfg.train, self.cfg.features
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        self.model = build_network(self.kind, tr.x1.shape[1], tr.x1.shape[2], tr.static.shape[1], self.cfg.model, tc,
                                   use_mask=fc.min_history < fc.seq_len)
        callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=tc.patience, restore_best_weights=True)]
        if tc.reduce_lr:
            callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=tc.reduce_lr_factor,
                                                               patience=tc.reduce_lr_patience, min_lr=tc.min_lr))
        class_weight = None
        if tc.class_weight:
            pos = float(tr.y.mean())
            class_weight = {0: 0.5 / max(1.0 - pos, 1e-6), 1: 0.5 / max(pos, 1e-6)}
        history = self.model.fit(self._inputs(tr), tr.y.astype("float32"),
                                 validation_data=(self._inputs(va), va.y.astype("float32")),
                                 epochs=tc.epochs, batch_size=tc.batch_size, callbacks=callbacks,
                                 class_weight=class_weight, shuffle=True, verbose=tc.verbose)
        val_loss = [float(v) for v in history.history["val_loss"]]
        return {"epochs_run": len(val_loss), "best_epoch": int(np.argmin(val_loss)) + 1, "best_val_loss": min(val_loss)}

    def predict(self, b: Batch) -> np.ndarray:
        return np.asarray(self.model.predict(self._inputs(b), batch_size=1024, verbose=0), dtype=np.float64).reshape(-1)

    def save(self, path: Path) -> None:
        self.model.save_weights(str(path))                 # weights only; rebuild with build_network + the saved config


def _summarise(b: Batch) -> np.ndarray:
    """Per-match table for the scikit-learn models: [last step | mean over steps] for each team, then static."""
    def pooled(x: np.ndarray, m: np.ndarray) -> tuple:
        w = m[..., None].astype(x.dtype)
        return x[:, -1, :], (x * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)

    return np.concatenate([*pooled(b.x1, b.m1), *pooled(b.x2, b.m2), b.static], axis=1)


class TabularEstimator:
    """scikit-learn baselines on a summary of the sequences. `logreg` doubles as the fast surrogate for searches."""

    def __init__(self, cfg: Config, kind: str = "logreg"):
        self.cfg, self.kind, self.model = cfg, kind, None

    def fit(self, tr: Batch, va: Batch, seed: int) -> dict:
        _require("sklearn")
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        xt, xv = _summarise(tr), _summarise(va)
        if self.kind == "logreg":                          # ridge strength picked on the validation split
            best = (np.inf, None, None)
            for c in (0.003, 0.01, 0.03, 0.1, 0.3):
                model = LogisticRegression(C=c, max_iter=3000).fit(xt, tr.y)
                p = np.clip(model.predict_proba(xv)[:, 1], 1e-7, 1 - 1e-7)
                loss = float(-np.mean(va.y * np.log(p) + (1 - va.y) * np.log(1 - p)))
                if loss < best[0]:
                    best = (loss, model, c)
            self.model = best[1]
            return {"best_val_loss": best[0], "C": best[2]}
        if self.kind == "random_forest":
            self.model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(xt, tr.y)
        elif self.kind == "svm":
            self.model = SVC(C=1.0, kernel="rbf", probability=True, random_state=seed).fit(xt, tr.y)
        else:
            raise ValueError(f"unknown tabular estimator {self.kind!r}")
        return {}

    def predict(self, b: Batch) -> np.ndarray:
        return self.model.predict_proba(_summarise(b))[:, 1].astype(np.float64)

    def save(self, path: Path) -> None:                    # nothing worth persisting for the baselines
        return None


def make_estimator(name: str, cfg: Config):
    if name in ("paper", "lstm"):
        return NetworkEstimator(cfg, name)
    if name in ("logreg", "random_forest", "svm"):
        return TabularEstimator(cfg, name)
    raise ValueError(f"estimator must be one of {ESTIMATORS}, got {name!r}")


# =============================================================================
# 9. EXPLAINERS  (§5)
# =============================================================================
def group_shapley(predict: Callable, explain: Batch, background: Batch, feature_groups: Sequence[str], groups: Sequence[str]) -> tuple:
    """Exact Shapley values of the model output with the feature GROUPS as players (paper eq. 1, Table-1 aggregates).

    v(S) = mean over background rows b of f(x with the groups outside S replaced by b), over all 2^G coalitions.
    A group covers its features for both teams and all L steps; static covariates travel with Team_Strength.
    Returns (phi [n, G], base value E_b f(b), f(x) [n]);  phi.sum(1) == f(x) - base  exactly.
    """
    n_groups = len(groups)
    if n_groups > 12:
        raise ValueError("too many feature groups for exact enumeration (2^G coalitions); merge some groups")
    fg = np.asarray(feature_groups, dtype=object)
    masks = np.arange(1 << n_groups)
    member = (masks[:, None] >> np.arange(n_groups)[None, :]) & 1                     # (C, G) coalition membership
    on = (member[:, :, None] * (fg[None, None, :] == np.asarray(groups, dtype=object)[None, :, None])).sum(1) > 0   # (C, d)
    static_on = member[:, list(groups).index(G_STRENGTH)].astype(bool) if G_STRENGTH in groups else np.ones(len(masks), bool)
    size = member.sum(1)
    weight = np.array([math.factorial(s) * math.factorial(n_groups - s - 1) / math.factorial(n_groups) for s in range(n_groups)])
    n_bg, seq_len = len(background), explain.x1.shape[1]
    ones = np.ones((len(masks) * n_bg, seq_len), dtype=bool)
    phi, fx = np.zeros((len(explain), n_groups)), np.zeros(len(explain))
    base = float(np.mean(predict(background)))
    for i in range(len(explain)):
        def hybrid(x: np.ndarray, bg: np.ndarray, sel: np.ndarray) -> np.ndarray:    # (C*B, ...) x where sel else background
            shape = (len(masks), n_bg) + x.shape
            return np.where(sel, np.broadcast_to(x, shape), np.broadcast_to(bg[None], shape)).reshape((len(masks) * n_bg,) + x.shape)
        b = Batch(hybrid(explain.x1[i], background.x1, on[:, None, None, :]), hybrid(explain.x2[i], background.x2, on[:, None, None, :]),
                  ones, ones, hybrid(explain.static[i], background.static, static_on[:, None, None]), np.zeros(len(ones), np.int8))
        v = predict(b).reshape(len(masks), n_bg).mean(1)                              # coalition values
        fx[i] = v[-1]
        for g in range(n_groups):
            without = masks[member[:, g] == 0]
            phi[i, g] = float(np.sum(weight[size[without]] * (v[without | (1 << g)] - v[without])))
    return phi, base, fx


def what_if(predict: Callable, ds: Dataset, scaler: Scaler, row: int, team: int, group: str, pct: float, last_k: int = 0,
            offsets: dict | None = None) -> tuple:
    """§5.1.2 - scale one group's raw inputs for one team by (1 + pct) over the last k steps (0 = all) and re-predict.

    `offsets` keeps shifted twins consistent with their source (e.g. disposals_rel = disposals - 450 is scaled as
    (x + 450) * (1 + pct) - 450; Elo is scaled around its initial value). Flags and clock features are left alone.
    Returns (probability before, probability after)."""
    offsets = offsets or {}
    one = np.array([row])
    before = float(predict(make_batch(ds, scaler, one))[0])
    key, mask_key = ("x1", "m1") if team == 1 else ("x2", "m2")
    original = getattr(ds, key)
    edited = original.copy()
    steps = slice(-last_k, None) if last_k else slice(None)
    valid = getattr(ds, mask_key)[row, steps]
    for k, feat in enumerate(ds.features):
        if feat.group == group and feat.name not in ("year_rel", "seq_position", "win"):
            off = offsets.get(feat.name, 0.0)
            values = edited[row, steps, k]
            edited[row, steps, k] = np.where(valid, (values + off) * (1.0 + pct) - off, values)
    setattr(ds, key, edited)
    try:
        after = float(predict(make_batch(ds, scaler, one))[0])
    finally:
        setattr(ds, key, original)
    return before, after


# =============================================================================
# 10. EXPERIMENT RUNNER + REPORT
# =============================================================================
SUMMARY_KEYS = ("n", "accuracy", "auc", "logloss", "brier", "adjusted_accuracy", "coinflip_accuracy", "band_adjusted_accuracy", "ece")
BAND_NAMES = ("highly", "moderately", "slightly", "coin_flip")


def _mean_sd(values: Sequence[float]) -> tuple:
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=np.float64)
    return (float(arr.mean()), float(arr.std())) if len(arr) else (float("nan"), float("nan"))


def _write_table(path: Path, columns: dict) -> None:
    pl = _require("polars")
    pl.DataFrame({k: (v.tolist() if isinstance(v, np.ndarray) else list(v)) for k, v in columns.items()}).write_csv(str(path))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def summarise_folds(rows: Sequence[dict]) -> dict:
    out: dict = {}
    for split in ("val", "test", "forward", "test_clean_rows", "test_leaked_rows"):
        have = [r[split] for r in rows if r.get(split, {}).get("n")]
        if have:
            out[split] = {k: _mean_sd([h[k] for h in have]) for k in SUMMARY_KEYS}
            out[split]["bands"] = {b: {"share": _mean_sd([h["bands"][b]["share"] for h in have])[0],
                                       "accuracy": _mean_sd([h["bands"][b]["accuracy"] for h in have])[0]} for b in BAND_NAMES}
    out["anchors"] = {k: _mean_sd([r["anchors"][k] for r in rows])[0] for k in rows[0]["anchors"]}
    if any("case_p" in r for r in rows):
        out["case_p"] = _mean_sd([r["case_p"] for r in rows if "case_p" in r])
    return out


def explain_run(ds: Dataset, est, scaler: Scaler, fold: Fold, cfg: Config, out_dir: Path | None) -> dict:
    """Grouped Shapley values on a sample of the test games, plus the case-study waterfall and what-if panel (§5)."""
    ec, rng = cfg.eval, np.random.default_rng(cfg.split.seed)
    full = ds.m1.all(axis=1) & ds.m2.all(axis=1) & ~ds.meta["leaked"]
    cand, bg_pool = fold.test[full[fold.test]], fold.train[full[fold.train]]
    idx = rng.choice(cand, size=min(ec.shap_instances, len(cand)), replace=False)
    bg = make_batch(ds, scaler, rng.choice(bg_pool, size=min(ec.shap_background, len(bg_pool)), replace=False))
    groups, fgroups = ds.groups, [f.group for f in ds.features]
    phi, base, fx = group_shapley(est.predict, make_batch(ds, scaler, idx), bg, fgroups, groups)
    out = {"base_value": base, "n_instances": int(len(idx)), "n_background": len(bg),
           "group_mean_abs": {g: float(np.abs(phi[:, j]).mean()) for j, g in enumerate(groups)}}
    case = np.flatnonzero(ds.meta["role"] == "case")
    if len(case) and full[case[0]]:
        c_phi, _, c_fx = group_shapley(est.predict, make_batch(ds, scaler, case[:1]), bg, fgroups, groups)
        out["case_waterfall"] = {"base_value": base, "prediction": float(c_fx[0]),
                                 "contributions": {g: float(c_phi[0, j]) for j, g in enumerate(groups)}}
        fc, panel = cfg.features, {}
        offsets = {"elo": -fc.elo_init, "disposals_rel": fc.disposal_baseline, "score_avg_3_delta": fc.score_baseline}
        for g in groups:
            for pct in (-0.40, -0.10, 0.10):
                before, after = what_if(est.predict, ds, scaler, int(case[0]), 1, g, pct, offsets=offsets)
                panel[f"{g} {pct:+.0%}"] = after - before
        out["case_what_if_team1"] = panel
    if out_dir is not None:
        _write_table(out_dir / "shap_groups.csv", {"match_id": ds.meta["match_id"][idx], "prediction": fx,
                                                   **{g: phi[:, j] for j, g in enumerate(groups)}})
    return out


def run_experiment(cfg: Config, tb: TeamGames, estimator: str = "paper", *, explain: bool = False, out_dir: Path | None = None,
                   keep_val: bool = False, save_model: bool = False) -> dict:
    """Build the dataset, fit one model per fold, score val / test / forward seasons / case study."""
    started = time.time()
    ds = build_dataset(tb, cfg)
    folds = make_folds(ds, cfg.split, cfg.train.seed)
    role, leaked = ds.meta["role"], ds.meta["leaked"]
    forward, case = np.flatnonzero(role == "forward"), np.flatnonzero(role == "case")
    rows: list = []
    pred: dict = {k: [] for k in ("fold", "split", "match_id", "date", "team1", "team2", "y", "p_team1")}
    est = scaler = None
    for fold in folds:
        scaler = fit_scaler(ds, fold.train)
        est = make_estimator(estimator, cfg)
        fit_info = est.fit(make_batch(ds, scaler, fold.train, mirror=cfg.features.mirror_train), make_batch(ds, scaler, fold.val), fold.seed)
        row = {"fold": fold.name, "n_train": int(len(fold.train)), "fit": fit_info, "anchors": anchors(ds, fold.test)}
        for split, idx in (("val", fold.val), ("test", fold.test), ("forward", forward)):
            if not len(idx):
                continue
            p = est.predict(make_batch(ds, scaler, idx))
            row[split] = evaluate(ds.y[idx], p, cfg.eval)
            if split == "test" and leaked[idx].any():
                row["test_clean_rows"] = evaluate(ds.y[idx][~leaked[idx]], p[~leaked[idx]], cfg.eval)
                row["test_leaked_rows"] = evaluate(ds.y[idx][leaked[idx]], p[leaked[idx]], cfg.eval)
            if split == "val":
                if keep_val:
                    row["val_pred"] = (ds.meta["season"][idx], ds.y[idx], p)
                continue
            for key, values in (("fold", [fold.name] * len(idx)), ("split", [split] * len(idx)), ("match_id", ds.meta["match_id"][idx]),
                                ("date", ds.meta["date"][idx]), ("team1", ds.meta["team1"][idx]), ("team2", ds.meta["team2"][idx]),
                                ("y", ds.y[idx]), ("p_team1", p)):
                pred[key].extend(np.asarray(values).tolist())
        if len(case):
            row["case_p"] = float(est.predict(make_batch(ds, scaler, case[:1]))[0])
        rows.append(row)
        LOG.info("  %-22s train %5d | val acc %.3f | test acc %.3f auc %.3f (n=%d)", fold.name, len(fold.train),
                 row["val"]["accuracy"], row["test"]["accuracy"], row["test"]["auc"], row["test"]["n"])
    out = {"estimator": estimator, "protocol": cfg.split.method, "lookahead": list(cfg.features.lookahead),
           "n_samples": int((role == "sample").sum()), "n_forward": int(len(forward)), "n_features": len(ds.features),
           "seq_len": cfg.features.seq_len, "seasons": [cfg.data.sample_start_season, cfg.data.sample_end_season],
           "case_study": list(cfg.data.case_study) if len(case) else [], "folds": rows, "summary": summarise_folds(rows)}
    if explain:
        out["explain"] = explain_run(ds, est, scaler, folds[-1], cfg, out_dir)
    out["seconds"] = round(time.time() - started, 1)
    if out_dir is not None:
        if save_model:
            est.save(out_dir / f"{estimator}.weights.h5")
        slim = {**out, "folds": [{k: v for k, v in r.items() if k != "val_pred"} for r in rows], "config": cfg_to_dict(cfg)}
        (out_dir / f"metrics_{estimator}.json").write_text(json.dumps(slim, indent=2, default=_json_default))
        _write_table(out_dir / f"predictions_{estimator}.csv", pred)
    return out


def print_report(res: dict) -> None:
    s = res["summary"]
    test = s["test"]

    def ms(pair: tuple) -> str:
        return f"{pair[0]:.3f} ± {pair[1]:.3f}"

    line = "=" * 92
    print(line)
    print(f" estimator={res['estimator']}   protocol={res['protocol']} ({len(res['folds'])} fold(s))   "
          f"samples={res['n_samples']:,} ({res['seasons'][0]}-{res['seasons'][1]})   L={res['seq_len']}   features={res['n_features']}")
    if res["lookahead"]:
        print(f" *** LOOK-AHEAD ENABLED ({', '.join(res['lookahead'])}) - forensic run, NOT a forecast ***")
    print(line)
    print(f" {'metric':44s}{'paper':>9s}   this run (mean ± sd over folds)")
    print(f" {'test accuracy, raw (threshold 0.5)':44s}{PAPER['accuracy']:9.3f}   {ms(test['accuracy'])}")
    print(f" {'test ROC AUC':44s}{PAPER['auc']:9.3f}   {ms(test['auc'])}")
    print(f" {'coin-flip adjusted accuracy (A11)':44s}{PAPER['adjusted_accuracy']:9.3f}   {ms(test['adjusted_accuracy'])}")
    print(f" {'accuracy on the excluded coin-flip games':44s}{PAPER['category_accuracy']['coin_flip']:9.3f}   {ms(test['coinflip_accuracy'])}")
    print(f" {'test games per fold':44s}{PAPER['n_test']:9d}   {test['n'][0]:.0f}")
    print(f" {'test log-loss / Brier / ECE':44s}{'-':>9s}   {test['logloss'][0]:.3f} / {test['brier'][0]:.3f} / {test['ece'][0]:.3f}")
    print(" confidence bands (share of games, accuracy)      paper acc")
    for band in BAND_NAMES:
        b = test["bands"][band]
        print(f"   {band:12s} {b['share']:6.1%}   {b['accuracy']:.3f}                {PAPER['category_accuracy'][band]:.3f}")
    for extra in ("test_clean_rows", "test_leaked_rows"):
        if extra in s:
            print(f" {extra.replace('_', ' '):44s}{'':9s}   accuracy {ms(s[extra]['accuracy'])}")
    a = s["anchors"]
    print(f" no-model anchors on the same test games: always Team 1 {a['team1_always']:.3f} | higher pre-game Elo {a['higher_elo']:.3f} (AUC {a['elo_auc']:.3f})")
    if "forward" in s:
        f = s["forward"]
        print(f" FORWARD seasons never seen in fitting (n={f['n'][0]:.0f}): accuracy {ms(f['accuracy'])} | AUC {ms(f['auc'])} | log-loss {f['logloss'][0]:.3f}")
    if "case_p" in s:
        date, t1, t2 = res["case_study"]
        print(f" case study {date}: P({t1} beat {t2}) = {ms(s['case_p'])}   (paper {PAPER['case_study_p_team1']:.3f})")
    if res["protocol"] == "walk_forward":
        for r in res["folds"]:
            print(f"   {r['fold']:22s} n={r['test']['n']:4d}  accuracy {r['test']['accuracy']:.3f}  AUC {r['test']['auc']:.3f}  log-loss {r['test']['logloss']:.3f}")
    if "explain" in res:
        e = res["explain"]
        print(f" grouped Shapley values, mean |phi| over {e['n_instances']} test games (base value {e['base_value']:.3f}; paper base 0.425)")
        for g, v in sorted(e["group_mean_abs"].items(), key=lambda kv: -kv[1]):
            ref = PAPER["group_mean_abs_shap"].get(g)
            print(f"   {g:22s} {v:.4f}   paper {ref:.4f}" if ref is not None else f"   {g:22s} {v:.4f}")
        if "case_waterfall" in e:
            w = e["case_waterfall"]
            steps = "  ".join(f"{g} {v:+.3f}" for g, v in sorted(w["contributions"].items(), key=lambda kv: -abs(kv[1])))
            print(f" case-study waterfall: base {w['base_value']:.3f} -> {w['prediction']:.3f} :  {steps}")
            big = sorted(e["case_what_if_team1"].items(), key=lambda kv: -abs(kv[1]))[:6]
            print(" case-study what-if (Team 1, change in win probability): " + "  ".join(f"[{k}] {v:+.3f}" for k, v in big))
    print(f" ({res['seconds']} s)")


# =============================================================================
# 11. LEAK CHECK  (run it after adding features)
# =============================================================================
def leak_check(tb: TeamGames, cfg: Config, n_probe: int = 12, seed: int = 0) -> list:
    """Future-scramble test: the inputs of a match must not change when the result and statistics of that match and
    of every later match are shuffled. Returns [(match_id, [feature names that changed])] - empty means clean.
    Fixture facts (date, teams, venue) and `kind="pregame"` extras are known before the bounce and are left alone."""
    rng = np.random.default_rng(seed)
    ds0 = build_dataset(tb, cfg)
    cand = np.flatnonzero(ds0.meta["role"] == "sample")
    post = ["goals", "behinds", *STAT_COLUMNS.values(), *[e.name for e in tb.extras if e.kind == "history"]]
    opp = np.arange(len(tb)) ^ 1
    failures = []
    for k in rng.choice(cand, size=min(n_probe, len(cand)), replace=False):
        mid = ds0.meta["match_id"][k]
        r0 = int(np.flatnonzero(tb.match_id == mid)[0])               # home row of the probed match (even index)
        cols = {name: values.copy() for name, values in tb.cols.items()}
        for name in post:
            cols[name][r0:] = rng.permutation(cols[name][r0:])
        cols["score"][r0:] = 6 * cols["goals"][r0:] + cols["behinds"][r0:]
        cols["opp_score"] = cols["score"][opp]
        ds1 = build_dataset(replace(tb, cols=cols), cfg)
        j = int(np.flatnonzero((ds1.meta["match_id"] == mid) & (ds1.meta["leaked"] == ds0.meta["leaked"][k]))[0])
        changed = (np.abs(ds0.x1[k] - ds1.x1[j]).max(axis=0) > 0) | (np.abs(ds0.x2[k] - ds1.x2[j]).max(axis=0) > 0)
        names = [f.name for f, c in zip(ds0.features, changed) if c]
        if ds0.static.shape[1] and not np.array_equal(ds0.static[k], ds1.static[j]):
            names.append("static covariates")
        if names:
            failures.append((int(mid), names))
    return failures


# =============================================================================
# 12. AMBIGUITY SEARCH  (Optuna)
# =============================================================================
# Each entry is one unresolved choice from the register at the top of the file. Edit freely.
SEARCH_SPACES: dict = {
    "paper": {                                   # leak-free readings of the paper only
        "data.sample_start_season": [2000, 2004, 2008, 2012],      # A1
        "features.team1": ["home", "away", "random"],              # A2
        "features.min_history": [12, 6],                           # A3
        "features.window_alignment": ["prior", "inclusive"],       # A4
        "features.elo_mov": ["log", "none", "sigmoid"],            # A5
        "features.elo_mov_c": [5.0, 10.0, 20.0],                   # A5 (only when elo_mov == "log")
        "features.elo_mov_alpha": [0.02, 0.05],                    # A5 (only when elo_mov == "sigmoid")
        "features.elo_mode": ["broadcast", "per_step"],            # A6
        "features.venue_mode": ["step", "target"],                 # A7
        "features.venue_min_games": [1, 3, 5],                     # A7
        "features.append_static_elo": [False, True],               # A8
        "features.mirror_train": [False, True],
        "train.reduce_lr": [True, False],                          # A10
    },
}
SEARCH_SPACES["forensic"] = {**SEARCH_SPACES["paper"], "features.lookahead": ["", *LOOKAHEAD_MODES]}
SEARCH_CONDITIONS = {"features.elo_mov_c": ("features.elo_mov", "log"), "features.elo_mov_alpha": ("features.elo_mov", "sigmoid")}
OBJECTIVES = ("paper_gap", "val_logloss", "val_accuracy", "val_auc")


def _cfg_get(cfg: Config, path: str) -> Any:
    section, _, name = path.partition(".")
    value = getattr(getattr(cfg, section), name)
    return ",".join(map(str, value)) if isinstance(value, tuple) else value


def _score_validation(res: dict, objective: str, core_from: int) -> tuple:
    """Objective on the validation predictions of seasons >= core_from (the games every trial has in common)."""
    acc, auc, loss = [], [], []
    for row in res["folds"]:
        season, y, p = row["val_pred"]
        m = evaluate(y[season >= core_from], p[season >= core_from], EvalConfig())
        acc.append(m["accuracy"]), auc.append(m["auc"]), loss.append(m["logloss"])
    acc_m, auc_m, loss_m = float(np.mean(acc)), float(np.mean(auc)), float(np.mean(loss))
    score = {"paper_gap": abs(acc_m - PAPER["accuracy"]) + abs(auc_m - PAPER["auc"]), "val_logloss": loss_m,
             "val_accuracy": -acc_m, "val_auc": -auc_m}[objective]
    return score, {"val_accuracy": acc_m, "val_auc": auc_m, "val_logloss": loss_m}


def run_search(cfg: Config, tb: TeamGames, estimator: str, out_dir: Path, *, space_name: str = "paper", objective: str = "paper_gap",
               n_trials: int = 40, timeout: float | None = None, storage: str | None = None) -> Config:
    """Search the unresolved choices; selection uses VALIDATION games only. Returns the best configuration."""
    optuna = _require("optuna")
    space = SEARCH_SPACES[space_name]
    starts = space.get("data.sample_start_season", [cfg.data.sample_start_season])
    core_from = max(starts) + 1 if len(starts) > 1 else cfg.data.sample_start_season

    def configure(params: dict) -> Config:
        c = cfg
        for key, value in params.items():
            c = cfg_set(c, key, value)
        return c

    def objective_fn(trial) -> float:
        params = {}
        for key, choices in space.items():
            cond = SEARCH_CONDITIONS.get(key)
            if cond is None or params.get(cond[0]) == cond[1]:
                params[key] = trial.suggest_categorical(key, choices)
        res = run_experiment(configure(params), tb, estimator, keep_val=True)
        score, detail = _score_validation(res, objective, core_from)
        for k, v in detail.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("test_accuracy_reference_only", res["summary"]["test"]["accuracy"][0])
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.split.seed),
                                study_name=f"afl_{space_name}_{objective}_{estimator}", storage=storage, load_if_exists=True)
    defaults = {k: _cfg_get(cfg, k) for k in space}
    study.enqueue_trial({k: v for k, v in defaults.items() if v in space[k]})          # the documented defaults go first
    study.optimize(objective_fn, n_trials=n_trials, timeout=timeout, catch=(Exception,))

    done = [t for t in study.trials if t.value is not None]
    if not done:
        raise SystemExit("no trial finished - re-run with -v to see why")
    done.sort(key=lambda t: t.value)
    keys = list(space)
    _write_table(out_dir / "search_trials.csv", {
        "trial": [t.number for t in done], objective: [t.value for t in done],
        **{k: [t.user_attrs.get(k) for t in done] for k in ("val_accuracy", "val_auc", "val_logloss", "test_accuracy_reference_only")},
        **{k: [str(t.params.get(k, "")) for t in done] for k in keys}})
    n_failed = len(study.trials) - len(done)
    print(f"\nsearch: {len(done)} finished trial(s), {n_failed} failed; objective={objective} on validation games of seasons >= {core_from}")
    for t in done[:5]:
        print(f"  #{t.number:<3d} {objective}={t.value:.4f}  val acc {t.user_attrs['val_accuracy']:.3f} auc {t.user_attrs['val_auc']:.3f}  "
              + " ".join(f"{k.split('.')[1]}={v}" for k, v in t.params.items() if v != defaults.get(k)))
    best = configure(done[0].params)
    (out_dir / "best_config.json").write_text(json.dumps(cfg_to_dict(best), indent=2))
    return best


# =============================================================================
# 13. FEATURE ABLATION  (does a new column help?)
# =============================================================================
def run_ablation(cfg: Config, load: Callable, candidates: Sequence[str], estimator: str, out_dir: Path) -> dict:
    """Baseline vs baseline + each candidate (and + all), on IDENTICAL folds and seeds; reports paired differences."""
    variants = {"baseline": ()}
    variants.update({f"+{name}": (name,) for name in candidates})
    if len(candidates) > 1:
        variants["+all"] = tuple(candidates)
    results = {}
    for label, names in variants.items():
        c = cfg_set(cfg, "features.extra", tuple(names))
        results[label] = run_experiment(c, load(c), estimator)
        LOG.info("ablation %-28s done", label)
    base = results["baseline"]["folds"]
    print(f"\nfeature ablation ({estimator}; paired over {len(base)} fold(s); negative log-loss change = better)")
    print(f" {'variant':28s}{'features':>9s}{'accuracy':>10s}{'d acc':>16s}{'d AUC':>16s}{'d log-loss':>18s}  folds better")
    table = {}
    for label, res in results.items():
        d = {k: [r["test"][k] - b["test"][k] for r, b in zip(res["folds"], base)] for k in ("accuracy", "auc", "logloss")}
        better = sum(x < 0 for x in d["logloss"])
        table[label] = {"n_features": res["n_features"], "accuracy": res["summary"]["test"]["accuracy"][0],
                        **{f"d_{k}": _mean_sd(v) for k, v in d.items()}, "folds_better": better}
        print(f" {label:28s}{res['n_features']:9d}{table[label]['accuracy']:10.3f}" + "".join(
            f"{_mean_sd(d[k])[0]:+9.4f}±{_mean_sd(d[k])[1]:.4f}" for k in ("accuracy", "auc", "logloss"))
            + (f"  {better}/{len(base)}" if label != "baseline" else ""))
    (out_dir / "ablation.json").write_text(json.dumps(table, indent=2, default=_json_default))
    return table


# =============================================================================
# 14. COMMAND LINE
# =============================================================================
def _audit(tb: TeamGames, cfg: Config, do_leak_check: bool) -> None:
    home = np.arange(0, len(tb), 2)
    print(f"matches: {len(home):,}   seasons {tb.season.min()}-{tb.season.max()}   teams {len(set(tb.team))}   venues {len(set(tb.venue))}")
    for note in tb.notes or ["no data-quality notes"]:
        print(f"  note: {note}")
    ds = build_dataset(tb, cfg)
    role = ds.meta["role"]
    sample = np.flatnonzero(role == "sample")
    print(f"sequences (L={cfg.features.seq_len}, min history {cfg.features.min_history}, seasons {cfg.data.sample_start_season}-"
          f"{cfg.data.sample_end_season}): {len(sample):,} in sample, {(role == 'forward').sum()} forward, {(role == 'case').sum()} case study")
    print(f"  a {cfg.split.test_fraction:.0%} test split is ~{cfg.split.test_fraction * len(sample):.0f} games (paper: {PAPER['n_test']:,})")
    a = anchors(ds, sample)
    print(f"  P(Team 1 wins) {a['team1_always']:.3f}   draws {(ds.meta['margin'][sample] == 0).sum()}   "
          f"higher pre-game Elo tips {a['higher_elo']:.3f} (AUC {a['elo_auc']:.3f})")
    print(f"features per step: {len(ds.features)}")
    for g in ds.groups:
        print(f"  {g:20s} " + ", ".join(f.name for f in ds.features if f.group == g))
    pregame = {e.name for e in tb.extras if e.kind == "pregame"}
    for k, feat in enumerate(ds.features):
        if feat.name in pregame:              # a "pregame" column that almost decides the result is probably post-match
            a = auc_score(ds.y[sample], ds.x1[sample, -1, k] - ds.x2[sample, -1, k])
            flag = "   <-- very strong for something known before the bounce: check it is not a post-match value" if abs(a - 0.5) > 0.30 else ""
            print(f"  pregame feature '{feat.name}': AUC of (Team 1 - Team 2) against the result = {a:.3f}{flag}")
    if do_leak_check:
        failures = leak_check(tb, cfg)
        if not failures:
            print("leak check: PASS - no input of any probed match changed when its own and all later results were shuffled")
        else:
            print(f"leak check: FAIL - {len(failures)} probed match(es) have inputs that depend on their own or later results:")
            for mid, names in failures[:5]:
                print(f"  match {mid}: {', '.join(names[:12])}{' ...' if len(names) > 12 else ''}")


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--results-csv", help="results file (two rows per match)")
    common.add_argument("--stats-csv", help="team statistics file")
    common.add_argument("--out-dir", default="afl_runs")
    common.add_argument("--config", help="JSON written by a previous run/search (e.g. best_config.json)")
    common.add_argument("--set", nargs="*", default=[], metavar="SECTION.FIELD=VALUE", help="override any config field, e.g. features.elo_mode=per_step")
    common.add_argument("--extra", nargs="*", help="extra feature names from EXTRA_STATS, or 'auto'")
    common.add_argument("--protocol", choices=("random", "chronological", "walk_forward"))
    common.add_argument("--estimator", default="paper", choices=ESTIMATORS)
    common.add_argument("--lookahead", nargs="*", choices=tuple(LOOKAHEAD_MODES), help="FORENSIC: enable deliberate look-ahead")
    common.add_argument("--repeats", type=int, help="number of re-splits / re-fits")
    common.add_argument("--epochs", type=int)
    common.add_argument("--fast-rnn", action="store_true", help="recurrent_dropout=0 so the GPU cuDNN kernels can be used (deviates from §3.1.2)")
    common.add_argument("-v", "--verbose", action="store_true")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_audit = sub.add_parser("audit", parents=[common], help="data checks, sample counts, feature list")
    p_audit.add_argument("--leak-check", action="store_true")
    p_run = sub.add_parser("run", parents=[common], help="fit and evaluate one configuration")
    p_run.add_argument("--baselines", action="store_true", help="also fit the plain LSTM / random forest / SVM / logistic baselines")
    p_run.add_argument("--explain", action="store_true", help="grouped Shapley values, case-study waterfall and what-if")
    p_run.add_argument("--save-model", action="store_true")
    p_search = sub.add_parser("search", parents=[common], help="Optuna search over the unresolved choices, then a final run")
    p_search.add_argument("--space", default="paper", choices=tuple(SEARCH_SPACES))
    p_search.add_argument("--objective", default="paper_gap", choices=OBJECTIVES)
    p_search.add_argument("--n-trials", type=int, default=40)
    p_search.add_argument("--timeout", type=float)
    p_search.add_argument("--storage", help="Optuna storage URL to make the study resumable, e.g. sqlite:///afl.db")
    p_search.add_argument("--search-repeats", type=int, default=2, help="re-splits per trial (more = less noise)")
    p_ablate = sub.add_parser("ablate", parents=[common], help="test extra features against the baseline on identical folds")
    p_ablate.add_argument("--candidates", nargs="*", help="defaults to everything given to --extra")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    cfg = cfg_from_dict(json.loads(Path(args.config).read_text())) if args.config else Config()
    if any("=" not in item for item in args.set):
        raise SystemExit("--set expects SECTION.FIELD=VALUE items")
    if any("=" not in item for item in args.set):
        raise SystemExit("--set expects SECTION.FIELD=VALUE items")
    if any("=" not in item for item in args.set):
        raise SystemExit("--set expects SECTION.FIELD=VALUE items")
    if any("=" not in item for item in args.set):
        raise SystemExit("--set expects SECTION.FIELD=VALUE items")
    if any("=" not in item for item in args.set):
        raise SystemExit("--set expects SECTION.FIELD=VALUE items")
    overrides = [tuple(item.split("=", 1)) for item in args.set]
    for key, value in (("data.results_csv", args.results_csv), ("data.stats_csv", args.stats_csv), ("split.method", args.protocol),
                       ("split.repeats", args.repeats), ("train.epochs", args.epochs),
                       ("features.extra", tuple(args.extra) if args.extra is not None else None),
                       ("features.lookahead", tuple(args.lookahead) if args.lookahead is not None else None),
                       ("model.rnn_recurrent_dropout", 0.0 if args.fast_rnn else None),
                       ("train.verbose", 2 if args.verbose else None), *overrides):
        if value is not None:
            cfg = cfg_set(cfg, key, value)

    def load(c: Config) -> TeamGames:
        return load_team_games(c.data, c.features.extra)

    tb = load(cfg)
    if args.command == "audit":
        _audit(tb, cfg, args.leak_check)
        return 0
    out_dir = Path(args.out_dir) / f"{args.command}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for note in tb.notes:
        LOG.info("data note: %s", note)
    if args.command == "search":
        cfg = run_search(cfg_set(cfg, "split.repeats", args.search_repeats), tb, args.estimator, out_dir, space_name=args.space,
                         objective=args.objective, n_trials=args.n_trials, timeout=args.timeout, storage=args.storage)
        cfg = cfg_set(cfg, "split.repeats", args.repeats or SplitConfig().repeats)
        tb = load(cfg)
        print("\nfinal evaluation of the selected configuration (test games were not used for selection):")
    if args.command == "ablate":
        candidates = args.candidates or [e.name for e in tb.extras]
        if not candidates:
            raise SystemExit("nothing to test: register columns in EXTRA_STATS and pass --extra <names> (or --extra auto)")
        run_ablation(cfg, load, candidates, args.estimator, out_dir)
    else:
        res = run_experiment(cfg, tb, args.estimator, explain=getattr(args, "explain", False), out_dir=out_dir,
                             save_model=getattr(args, "save_model", False))
        print_report(res)
        if getattr(args, "baselines", False):
            print("\nbaselines on the same folds (Fig. 2a)            paper   this run")
            for name, key in (("lstm", "lstm"), ("random_forest", "random_forest"), ("svm", "svm"), ("logreg", None)):
                if name != args.estimator:
                    b = run_experiment(cfg, tb, name, out_dir=out_dir)["summary"]["test"]["accuracy"]
                    ref = f"{PAPER['baselines'][key]:.3f}" if key else "  -  "
                    print(f"  {name:44s} {ref}   {b[0]:.3f} ± {b[1]:.3f}")
    (out_dir / "config.json").write_text(json.dumps(cfg_to_dict(cfg), indent=2))
    print(f"outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
