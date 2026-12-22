"""Run repeated LIME explanations on one real product to evaluate stability.

This is an explicit, opt-in scientific evaluation helper. It makes real Gemini
calls (never mock), so it refuses to run unless ``--confirm-live-calls`` is
provided. It uses an isolated temporary database and storage copy: the real
database, crops and cached explanations are never modified.

Usage (from ``backend/``):

    python scripts/run_lime_experiments.py --batch-id 1 --track-id 1 --dry-run
    python scripts/run_lime_experiments.py --batch-id 1 --track-id 1 ^
        --seeds 42,43,44 --perturbations 40 --superpixels 6 ^
        --confirm-live-calls --output storage/lime_experiments.json

The report contains per-run scores, API calls, duration, contributions and
pairwise stability metrics computed by
``app.services.lime_evaluation.compute_stability_metrics``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running as ``python scripts/run_lime_experiments.py`` from backend/.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings, get_settings
from app.database import SessionLocal
from app.models import Base, InspectionBatch, ProductInspection
from app.services.gemini_evaluator import GeminiImageEvaluator
from app.services.lime_evaluation import compute_stability_metrics
from app.services.lime_explainer import (
    LimeParameters,
    all_masked_key,
    all_visible_key,
    decode_rgb_image,
    generate_lime_mask_matrix,
    mask_key,
    segment_image,
)
from app.services.lime_service import (
    LIME_CRITERIA,
    check_lime_availability,
    run_lime_for_product,
    stored_criterion_probability,
)
from app.services.xai_service import resolve_evidence_file


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            seed = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid seed: {part!r}") from exc
        if seed < 0 or seed > 2_147_483_647:
            raise argparse.ArgumentTypeError("Seeds must be between 0 and 2147483647.")
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    return seeds


def _estimate_calls(
    crop_bytes: bytes,
    *,
    criterion: str,
    parameters: LimeParameters,
    seeds: list[int],
) -> dict[str, Any]:
    image_rgb = decode_rgb_image(crop_bytes)
    segments = segment_image(image_rgb, parameters)
    actual_superpixels = int(segments.max()) + 1
    visible_key = all_visible_key(actual_superpixels)
    masked_key = all_masked_key(actual_superpixels)
    total_unique_masks = 0
    max_calls_per_run = 0
    for seed in seeds:
        matrix = generate_lime_mask_matrix(
            parameters.num_perturbations, actual_superpixels, seed
        )
        keys = {mask_key(row) for row in matrix} | {visible_key, masked_key}
        total_unique_masks += len(keys)
        max_calls_per_run = max(max_calls_per_run, len(keys))
    return {
        "criterion": criterion,
        "seeds": seeds,
        "requested_perturbations": parameters.num_perturbations,
        "requested_superpixels": parameters.num_superpixels,
        "actual_superpixels": actual_superpixels,
        "max_api_calls_per_run": max_calls_per_run,
        "max_total_api_calls": total_unique_masks,
        "questions_per_call": 7,
    }


def _build_isolated_product(
    db,
    settings: Settings,
    source_fields: dict[str, Any],
    crop_bytes: bytes,
) -> ProductInspection:
    batch = InspectionBatch(
        original_video_filename="lime_experiment_isolated.mp4",
        original_video_path="uploads/lime_experiment_isolated.mp4",
        status="COMPLETED",
    )
    db.add(batch)
    db.flush()
    track_id = int(source_fields["track_id"])
    crop_rel = f"crops/batch_{batch.id:04d}/track_{track_id:04d}.jpg"
    crop_path = settings.storage_path / crop_rel
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(crop_bytes)
    product = ProductInspection(
        batch_id=batch.id,
        track_id=track_id,
        frame_number=int(source_fields["frame_number"]),
        timestamp_seconds=float(source_fields["timestamp_seconds"]),
        crop_path=crop_rel,
        yolo_confidence=float(source_fields["yolo_confidence"]),
        verdict=source_fields["verdict"],
        severity=source_fields["severity"],
        defect_scores=source_fields["defect_scores"],
        detected_defects=source_fields["detected_defects"],
        is_mock=False,
        gemini_response=source_fields["gemini_response"],
    )
    db.add(product)
    db.commit()
    db.refresh(product)
    return product


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate LIME stability across seeds on one real product. "
            "Makes real Gemini calls only with --confirm-live-calls."
        )
    )
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--track-id", type=int, required=True)
    parser.add_argument(
        "--criterion",
        default="scratches_cracks",
        choices=list(LIME_CRITERIA),
    )
    parser.add_argument("--seeds", type=_parse_seeds, default=_parse_seeds("42,43,44"))
    parser.add_argument("--perturbations", type=int, default=None)
    parser.add_argument("--superpixels", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print segmentation/API-call estimates without calling Gemini.",
    )
    parser.add_argument(
        "--confirm-live-calls",
        action="store_true",
        help="Explicitly allow real Gemini API calls.",
    )
    args = parser.parse_args(argv)

    production_settings = get_settings()
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, args.batch_id)
        if batch is None:
            print(f"ERROR: batch {args.batch_id} not found.", file=sys.stderr)
            return 2
        product = (
            db.query(ProductInspection)
            .filter(
                ProductInspection.batch_id == args.batch_id,
                ProductInspection.track_id == args.track_id,
            )
            .one_or_none()
        )
        if product is None:
            print(
                f"ERROR: product track {args.track_id} not found in batch {args.batch_id}.",
                file=sys.stderr,
            )
            return 2
        available, reason, message = check_lime_availability(
            product, production_settings, criterion=args.criterion
        )
        if not available:
            print(f"ERROR: LIME unavailable ({reason}): {message}", file=sys.stderr)
            return 2
        stored_probability = stored_criterion_probability(product, args.criterion)
        if stored_probability is None:
            print("ERROR: no stored score for this criterion.", file=sys.stderr)
            return 2
        crop_path, crop_reason = resolve_evidence_file(
            production_settings,
            kind="crop",
            stored_path=product.crop_path,
            batch_id=int(product.batch_id),
            track_id=int(product.track_id),
        )
        if crop_path is None:
            print(f"ERROR: crop unavailable ({crop_reason}).", file=sys.stderr)
            return 2
        crop_bytes = crop_path.read_bytes()
        source_fields = {
            "track_id": int(product.track_id),
            "frame_number": int(product.frame_number or 0),
            "timestamp_seconds": float(product.timestamp_seconds or 0.0),
            "yolo_confidence": float(product.yolo_confidence or 0.0),
            "verdict": product.verdict,
            "severity": product.severity,
            "defect_scores": product.defect_scores,
            "detected_defects": product.detected_defects,
            "gemini_response": product.gemini_response,
        }
        source_snapshot = {
            "batch_id": int(product.batch_id),
            "track_id": int(product.track_id),
            "criterion": args.criterion,
            "stored_score_points": round(stored_probability * 100.0, 4),
            "crop_sha256": hashlib.sha256(crop_bytes).hexdigest(),
            "gemini_model": production_settings.gemini_model,
            "gemini_api_version": production_settings.gemini_api_version,
        }

    perturbations = (
        args.perturbations
        if args.perturbations is not None
        else production_settings.lime_default_perturbations
    )
    superpixels = (
        args.superpixels
        if args.superpixels is not None
        else production_settings.lime_default_superpixels
    )
    if not (
        production_settings.lime_min_perturbations
        <= perturbations
        <= production_settings.lime_max_perturbations
    ):
        print("ERROR: perturbations outside configured LIME bounds.", file=sys.stderr)
        return 2
    if not (
        production_settings.lime_min_superpixels
        <= superpixels
        <= production_settings.lime_max_superpixels
    ):
        print("ERROR: superpixels outside configured LIME bounds.", file=sys.stderr)
        return 2
    parameters = LimeParameters(
        num_perturbations=perturbations,
        num_superpixels=superpixels,
        seed=args.seeds[0],
        mask_mode=production_settings.lime_mask_mode,
        weak_threshold=production_settings.lime_weak_contribution_threshold,
        jpeg_quality=production_settings.lime_jpeg_quality,
        compactness=production_settings.lime_compactness,
    )
    estimate = _estimate_calls(
        crop_bytes,
        criterion=args.criterion,
        parameters=parameters,
        seeds=args.seeds,
    )
    if args.dry_run or not args.confirm_live_calls:
        print(json.dumps({"estimate": estimate, "source": source_snapshot}, indent=2))
        if not args.dry_run:
            print(
                "No Gemini call made. Add --confirm-live-calls to run the live "
                "experiment.",
                file=sys.stderr,
            )
        return 0

    if production_settings.gemini_effective_mode != "live":
        print(
            "ERROR: LIME experiments require live Gemini configuration.",
            file=sys.stderr,
        )
        return 2

    runs_report: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosmeticvision_lime_eval_") as temp:
        isolated_settings = production_settings.model_copy(
            update={"storage_dir": temp}
        )
        isolated_settings.lime_dir.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            f"sqlite:///{isolated_settings.database_path.as_posix()}"
        )
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)
        try:
            with Session() as db:
                product = _build_isolated_product(
                    db, isolated_settings, source_fields, crop_bytes
                )
                for seed in args.seeds:
                    seed_params = LimeParameters(
                        num_perturbations=perturbations,
                        num_superpixels=superpixels,
                        seed=seed,
                        mask_mode=production_settings.lime_mask_mode,
                        weak_threshold=production_settings.lime_weak_contribution_threshold,
                        jpeg_quality=production_settings.lime_jpeg_quality,
                        compactness=production_settings.lime_compactness,
                    )
                    evaluator = GeminiImageEvaluator(isolated_settings)
                    outcome = run_lime_for_product(
                        db,
                        product,
                        settings=isolated_settings,
                        parameters=seed_params,
                        criterion=args.criterion,
                        evaluator=evaluator,
                    )
                    row = outcome.row
                    summary = row.perturbation_summary or {}
                    runs_report.append(
                        {
                            "seed": seed,
                            "reference_probability": row.reference_probability,
                            "reference_score_points": round(
                                row.reference_probability * 100.0, 4
                            ),
                            "local_model_r2": row.local_model_r2,
                            "contributions": row.contributions,
                            "top_regions": row.top_regions,
                            "api_calls_successful": summary.get(
                                "api_calls_successful"
                            ),
                            "api_calls_attempted": summary.get(
                                "api_calls_attempted"
                            ),
                            "retries": summary.get("retries"),
                            "cache_hits": summary.get("cache_hits"),
                            "duration_ms": summary.get("duration_ms"),
                            "tokens": summary.get("tokens"),
                            "all_masked_delta_points": summary.get(
                                "all_masked_delta_points"
                            ),
                            "min_score_points": summary.get("min_score_points"),
                            "max_score_points": summary.get("max_score_points"),
                            "std_score_points": summary.get("std_score_points"),
                            "changed_count": summary.get("changed_count"),
                        }
                    )
                    print(
                        f"Seed {seed}: score={row.reference_probability * 100.0:.1f} pts, "
                        f"R2={row.local_model_r2:.3f}, "
                        f"api_calls={summary.get('api_calls_successful')}, "
                        f"duration_ms={summary.get('duration_ms')}",
                        file=sys.stderr,
                    )
        finally:
            engine.dispose()

    stability = compute_stability_metrics(runs_report)
    report = {
        "schema_version": "1.0",
        "source": source_snapshot,
        "parameters": {
            "num_perturbations": perturbations,
            "num_superpixels": superpixels,
            "mask_mode": production_settings.lime_mask_mode,
            "weak_threshold": production_settings.lime_weak_contribution_threshold,
            "jpeg_quality": production_settings.lime_jpeg_quality,
            "compactness": production_settings.lime_compactness,
        },
        "estimate": estimate,
        "stability": stability,
        "runs": runs_report,
        "notes": [
            "Chaque exécution utilise le même crop, les mêmes paramètres et une graine LIME différente.",
            "Les appels Gemini restent non déterministes : la stabilité mesure aussi cette variabilité.",
            "Les zones influentes ne sont pas une localisation certaine d'un défaut.",
            "La cohérence avec les défauts visibles se vérifie manuellement en comparant la superposition au crop.",
        ],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
