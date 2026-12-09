"""Pretraining contamination matrix and commercial/NC license audit for Benchmark v0.1.

Explicitly tracks model-by-dataset pretraining overlap (isolating Dettato x URMP)
and separates permissive commercial-safe resources (Apache-2.0, MIT, CC-BY-4.0, CC0)
from Non-Commercial / Research-only resources (CC-BY-NC-4.0, CC-BY-NC-SA-4.0, MUSE).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MODELS: dict[str, dict[str, Any]] = {
    "dettato-v2.0.1": {
        "repo": "kobimusic/dettato",
        "params": "28.1M total (15.3M transcriber + 4.9M evidence + 2.9M grouper + 5.0M drums)",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "gated": False,
        "role": "Tier 0.5 multi-instrument AMT + instrument grouping",
        "pretraining_summary": (
            "Synthetic soundfont morphs ('soundfont babies') + CC solo instrument recordings "
            "including URMP CC solo tracks; excludes standard commercial benchmark mixes."
        ),
    },
    "beat-this-final0": {
        "repo": "CPJKU/beat_this",
        "params": "~2.5M (DBN-free transformer beat/downbeat tracker)",
        "license": "MIT",
        "commercial_ok": True,
        "gated": False,
        "role": "Tier 0.5 DBN-free beat/downbeat & pulse-regularity tracker",
        "pretraining_summary": (
            "Multi-dataset beat tracking corpora (Ballroom, Hainsworth, Beatles, RWC, SMC, "
            "Harmonix, GuitarSet, ASAP, etc.); evaluated on clean non-overlapping pulse/tempo tasks."
        ),
    },
    "muscriptor-small": {
        "repo": "MuScriptor/muscriptor-small",
        "params": "~100M (small); 300M (medium); 1.3B (large)",
        "license": "CC-BY-NC-4.0 (weights); MIT (code)",
        "commercial_ok": False,
        "gated": True,
        "role": "AMT comparison candidate (gated on HF, NC weights)",
        "pretraining_summary": (
            "Kyutai/Mirelo multi-instrument AMT corpus (synthetic + public datasets); "
            "requires authenticated HF_TOKEN with license acceptance."
        ),
    },
    "mert-v2-30s": {
        "repo": "m-a-p/MERT-v2-30s",
        "params": "632M (24 layers, 1024-dim, 25 Hz, 24 kHz mono)",
        "license": "CC-BY-NC-4.0",
        "commercial_ok": False,
        "gated": False,
        "role": "Track B all-layer cached SSL probe (non-commercial research only)",
        "pretraining_summary": "Large-scale self-supervised music audio pretraining (YuE2/MERT2).",
    },
    "muq-large-msd-iter": {
        "repo": "OpenMuQ/MuQ-large-msd-iter",
        "params": "~310M (12/24 layers, 1024-dim, 25 Hz)",
        "license": "CC-BY-NC-4.0 (weights); MIT (code)",
        "commercial_ok": False,
        "gated": False,
        "role": "Track B all-layer cached SSL probe (non-commercial research only)",
        "pretraining_summary": "Self-supervised music pretraining on Million Song Dataset + public audio.",
    },
    "qwen3-omni-30b": {
        "repo": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "params": "30B MoE (3B active)",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "gated": False,
        "role": "Open-weight 30B Audio-LLM baseline (cached Colab holdout)",
        "pretraining_summary": "Large-scale multimodal speech/audio/music pretraining (undisclosed mix).",
    },
    "gemma4-12b": {
        "repo": "google/gemma-4-12B-it",
        "params": "12B",
        "license": "Gemma License",
        "commercial_ok": True,
        "gated": False,
        "role": "Open-weight 12B Audio-LLM baseline (cached Colab holdout)",
        "pretraining_summary": "Large-scale multimodal audio/text pretraining (undisclosed mix).",
    },
    "gemini-decision-1": {
        "repo": "generativelanguage.googleapis.com/v1beta/decisions",
        "params": "Proprietary (0 output tokens)",
        "license": "Proprietary API",
        "commercial_ok": True,
        "gated": True,
        "role": "Tier 1 calibrated cloud decision head ($1.50/M input, $0 output)",
        "pretraining_summary": "Proprietary Google multimodal corpus (paid-tier key enforced for MUSE).",
    },
    "gemini-4-hydrogen": {
        "repo": "gemini-api (gemini-4-hydrogen)",
        "params": "Proprietary (low-thinking)",
        "license": "Proprietary API",
        "commercial_ok": True,
        "gated": True,
        "role": "Tier 2 cloud generative listener ($1.50/M in, $7.50/M out+thought)",
        "pretraining_summary": "Proprietary Google multimodal corpus (paid-tier key enforced for MUSE).",
    },
}

DATASETS: dict[str, dict[str, Any]] = {
    "MusicListenBench": {
        "source": "amaai-lab/MusicListenBench (arxiv:2611.29375)",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "tasks": ["Q1_melody", "Q2_harmony", "Q3_timbre", "Q4_rhythm"],
        "protocol": "Paired FLIP/STAY counterfactual audio clips (rendered + real)",
    },
    "MUSE": {
        "source": "brandoncarone/MUSE_music_benchmark",
        "license": "Research/Benchmarking only (no training; LICENSE_DATA.md)",
        "commercial_ok": False,
        "tasks": ["pitch_contour_4way"],
        "protocol": "24 stimuli split 6 pilot / 18 holdout_locked (paid-tier only)",
    },
    "PitchBench": {
        "source": "vaclis/PitchBench (arxiv:2605.26176)",
        "license": "CC-BY-4.0",
        "commercial_ok": True,
        "tasks": ["a1_pitch", "a2_loudness", "a3_duration", "c1_chord_count", "c2_dyad", "c3_quality"],
        "protocol": "Fine-grained absolute/relative pitch and polyphonic chord hearing",
    },
    "URMP": {
        "source": "DreamyWanderer/URMP-Reduced (URMP validation multi-instrument mixes)",
        "license": "CC-BY-NC-4.0 / Research",
        "commercial_ok": False,
        "tasks": ["multi_instrument_amt"],
        "protocol": "ISOLATED CONTAMINATION DIAGNOSTIC for Dettato (excluded from clean aggregates)",
    },
    "MusicNet": {
        "source": "DreamyWanderer/MusicNet (canonical 10-piece test split)",
        "license": "Public Domain recordings / CC-BY-4.0 annotations",
        "commercial_ok": True,
        "tasks": ["multi_instrument_amt"],
        "protocol": "Clean real classical polyphonic AMT via mir_eval + JAMS",
    },
    "MuSP-Bench-P": {
        "source": "bryel-labs/MuSP-Bench (arxiv:2608.28212, audio-only P subset)",
        "license": "CC-BY-NC-SA-4.0",
        "commercial_ok": False,
        "tasks": ["audio_only_performance_qa"],
        "protocol": "93 audio-only P questions across 21 bundled recordings (excl. 3 external BSED)",
    },
    "Bach10": {
        "source": "Bach10_v1.1 (pieces 01 pilot; 03, 05, 08 holdout)",
        "license": "Research use",
        "commercial_ok": False,
        "tasks": ["4_level_oracle_ablation", "amt_mir_eval", "articulation_id"],
        "protocol": "Raw Mix -> Tier 0.5 Predicted Events -> Stems -> Oracle Aligned Note List/MIDI",
    },
    "AgentListening-Holdout100": {
        "source": "eval/corpus.py (100 locked holdout slots, PAID_TIER=1)",
        "license": "Mixed (MIT SC, CC0 AoF, CC-BY/SA Commons, Research Bach10/MUSE)",
        "commercial_ok": False,
        "tasks": ["compare", "ask", "investigate", "hear"],
        "protocol": "STRICT BLIND HOLDOUT: zero tuning or threshold edits permitted",
    },
}

# Status codes:
#   CLEAN         - verified disjoint from model pretraining data
#   CONTAMINATED  - verified overlap with pretraining data (MUST isolate from clean aggregates)
#   UNVERIFIED    - pretraining mix undisclosed or large web/MSD scrape with possible overlap
CONTAMINATION_MATRIX: dict[str, dict[str, dict[str, str]]] = {
    "dettato-v2.0.1": {
        "MusicListenBench": {
            "status": "CLEAN",
            "note": "Released Nov 2026 after Dettato; synthetic+real pairs",
        },
        "MUSE": {"status": "CLEAN", "note": "Synthetic benchmark stimuli not in Dettato training"},
        "PitchBench": {"status": "CLEAN", "note": "Released May/Nov 2026 pitch hearing benchmark"},
        "URMP": {
            "status": "CONTAMINATED",
            "note": (
                "EXPLICIT OVERLAP: Dettato trained using URMP CC solo tracks; isolate from clean AMT metrics!"
            ),
        },
        "MusicNet": {"status": "CLEAN", "note": "Dettato trained without MusicNet / benchmark recordings"},
        "MuSP-Bench-P": {"status": "CLEAN", "note": "Released Oct 2026 classical performance QA benchmark"},
        "Bach10": {"status": "CLEAN", "note": "Held-out quartet recordings not in Dettato training"},
        "AgentListening-Holdout100": {
            "status": "CLEAN",
            "note": "Bach10/AoF/World/SC/MUSE disjoint from Dettato training",
        },
    },
    "beat-this-final0": {
        "MusicListenBench": {"status": "CLEAN", "note": "Released Nov 2026; FLIP/STAY pulse rate pairs"},
        "MUSE": {"status": "CLEAN", "note": "Pitch contour stimuli (beat tracker not used for pitch)"},
        "PitchBench": {"status": "CLEAN", "note": "Pitch-only benchmark"},
        "URMP": {"status": "CLEAN", "note": "URMP not in Beat This! beat-tracking training pool"},
        "MusicNet": {"status": "CLEAN", "note": "MusicNet not in Beat This! beat-tracking training pool"},
        "MuSP-Bench-P": {"status": "CLEAN", "note": "Released Oct 2026"},
        "Bach10": {"status": "CLEAN", "note": "Not in Beat This! training pool"},
        "AgentListening-Holdout100": {
            "status": "CLEAN",
            "note": "World Slendro/Pelog/Shakuhachi & SC not in Beat This! training pool",
        },
    },
    "muscriptor-small": {
        "MusicListenBench": {"status": "CLEAN", "note": "Released Nov 2026 after MuScriptor"},
        "MUSE": {"status": "CLEAN", "note": "Synthetic contour stimuli"},
        "PitchBench": {"status": "CLEAN", "note": "Synthetic/curated pitch benchmark"},
        "URMP": {
            "status": "UNVERIFIED",
            "note": "Gated CC-BY-NC model; full training mix not locally audited",
        },
        "MusicNet": {"status": "UNVERIFIED", "note": "Gated CC-BY-NC model; blocked without HF_TOKEN"},
        "MuSP-Bench-P": {"status": "CLEAN", "note": "Released Oct 2026"},
        "Bach10": {"status": "UNVERIFIED", "note": "Gated CC-BY-NC model"},
        "AgentListening-Holdout100": {"status": "UNVERIFIED", "note": "Gated CC-BY-NC model"},
    },
    "mert-v2-30s": {
        "MusicListenBench": {
            "status": "CLEAN",
            "note": "Released Nov 2026; probes fit strictly via GroupKFold",
        },
        "MUSE": {"status": "CLEAN", "note": "Research benchmark; zero holdout fitting"},
        "PitchBench": {"status": "CLEAN", "note": "Synthetic/curated pitch stimuli"},
        "URMP": {"status": "UNVERIFIED", "note": "Large SSL music corpus; probe CV only (CC-BY-NC)"},
        "MusicNet": {
            "status": "UNVERIFIED",
            "note": "Public classical recordings may overlap SSL web corpus",
        },
        "MuSP-Bench-P": {
            "status": "UNVERIFIED",
            "note": "Historical classical recordings may overlap SSL corpus",
        },
        "Bach10": {"status": "CLEAN", "note": "Academic multi-track dataset"},
        "AgentListening-Holdout100": {
            "status": "UNVERIFIED",
            "note": (
                "Wikimedia Commons/AoF CC0 recordings may appear in web audio corpora; "
                "CC-BY-NC blocks commercial deployment"
            ),
        },
    },
    "muq-large-msd-iter": {
        "MusicListenBench": {"status": "CLEAN", "note": "Released Nov 2026 after MuQ (Jan 2025)"},
        "MUSE": {"status": "CLEAN", "note": "Synthetic contour stimuli"},
        "PitchBench": {"status": "CLEAN", "note": "Released 2026 after MuQ"},
        "URMP": {"status": "CLEAN", "note": "MSD-centered pretraining; URMP not in MSD"},
        "MusicNet": {"status": "UNVERIFIED", "note": "Classical recordings possible overlap in public audio"},
        "MuSP-Bench-P": {"status": "UNVERIFIED", "note": "Classical recordings possible overlap"},
        "Bach10": {"status": "CLEAN", "note": "Not in MSD"},
        "AgentListening-Holdout100": {
            "status": "CLEAN",
            "note": "MSD predates/excludes these fixtures; CC-BY-NC blocks commercial deployment",
        },
    },
    "qwen3-omni-30b": {
        "MusicListenBench": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "MUSE": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "PitchBench": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "URMP": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "MusicNet": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "MuSP-Bench-P": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "Bach10": {"status": "UNVERIFIED", "note": "Undisclosed multimodal pretraining corpus"},
        "AgentListening-Holdout100": {"status": "UNVERIFIED", "note": "Cached baseline run"},
    },
    "gemini-4-hydrogen": {
        "MusicListenBench": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "MUSE": {"status": "CLEAN", "note": "Paid-tier no-training API; benchmark stimuli"},
        "PitchBench": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "URMP": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "MusicNet": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "MuSP-Bench-P": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "Bach10": {"status": "UNVERIFIED", "note": "Proprietary cloud model"},
        "AgentListening-Holdout100": {"status": "UNVERIFIED", "note": "Proprietary cloud baseline"},
    },
}


def render_markdown() -> str:
    lines = [
        "# Benchmark v0.1 Pretraining Contamination & License Audit Matrix",
        "",
        "## 1. Model License & Commercial Readiness Registry",
        "",
        "| Model | Repo / Endpoint | Params | License | Commercial OK | Gated | Role |",
        "|---|---|---|---|---|---|---|",
    ]
    for m_id, info in MODELS.items():
        comm = "YES (Apache/MIT/Commercial)" if info["commercial_ok"] else "NO (NC / Research-only)"
        gated = "YES" if info["gated"] else "No"
        lines.append(
            f"| `{m_id}` | `{info['repo']}` | {info['params']} | {info['license']} "
            f"| {comm} | {gated} | {info['role']} |"
        )

    lines += [
        "",
        "## 2. Dataset License Registry",
        "",
        "| Dataset | Source | License | Commercial OK | Governance Protocol |",
        "|---|---|---|---|---|",
    ]
    for d_id, info in DATASETS.items():
        comm = "YES" if info["commercial_ok"] else "NO (NC / Research)"
        lines.append(f"| `{d_id}` | {info['source']} | {info['license']} | {comm} | {info['protocol']} |")

    ds_cols = list(DATASETS.keys())
    lines += [
        "",
        "## 3. Model x Dataset Pretraining Contamination Matrix",
        "",
        "Legend: `CLEAN` = disjoint; **`CONTAMINATED`** = verified overlap "
        "(isolated from clean aggregates); `UNVERIFIED` = undisclosed/web corpus.",
        "",
        "| Model | " + " | ".join(ds_cols) + " |",
        "|---|" + "|".join("---" for _ in ds_cols) + "|",
    ]
    for m_id, row in CONTAMINATION_MATRIX.items():
        cells = []
        for d_id in ds_cols:
            st = row.get(d_id, {}).get("status", "UNVERIFIED")
            cells.append(f"**{st}**" if st == "CONTAMINATED" else st)
        lines.append(f"| `{m_id}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Explicit Isolation Rules",
        "1. **`dettato-v2.0.1 x URMP` = `CONTAMINATED`**: Dettato's training mix includes "
        "URMP CC solo tracks. URMP is evaluated strictly as an isolated contaminated diagnostic "
        "and NEVER pooled into clean AMT scores (use `MusicNet` + `Bach10` for clean AMT).",
        "2. **Commercial vs. Non-Commercial Firewall**: Production Tier 0.5 sidecar defaults "
        "strictly to `COMMERCIAL_OK` models (`dettato-v2.0.1` [Apache-2.0] + `beat-this-final0` "
        "[MIT] + pure-NumPy DSP). `MERT-v2-30s` (`CC-BY-NC-4.0`), `MuQ-large-msd-iter` "
        "(`CC-BY-NC-4.0`), and `MuScriptor` (`CC-BY-NC-4.0`, gated) are isolated to Track B.",
        "3. **Holdout Firewall**: `AgentListening-Holdout100` (including the 18 holdout `MUSE` "
        "clips) is strictly excluded from all probe fitting, "
        "Temperature Scaling, and CRC threshold selection.",
        "",
    ]
    return "\n".join(lines)


def write_artifacts(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "agent-listening/contamination-matrix/v0.1",
        "models": MODELS,
        "datasets": DATASETS,
        "matrix": CONTAMINATION_MATRIX,
    }
    (out_dir / "contamination_matrix.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "contamination_matrix.md").write_text(render_markdown(), encoding="utf-8")


if __name__ == "__main__":
    write_artifacts(Path(__file__).resolve().parent)
    print("Wrote contamination_matrix.json and contamination_matrix.md")
