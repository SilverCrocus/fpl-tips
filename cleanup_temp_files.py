#!/usr/bin/env python3
"""
Cleanup script to remove temporary, debug, and analysis files from the repository.
Run this to declutter the repo before committing.
"""

import os
from pathlib import Path
import shutil

# Files and directories to remove
TEMP_FILES = [
    # Root level analysis/debug scripts
    "analyze_milp_budget.py",
    "analyze_salah_bruno.py",
    "analyze_gk_def_patterns.py",
    "analyze_historical_gk_def.py",
    "check_feature_importance.py",
    "calibration_deep_dive.py",
    "model_calibration_analysis.py",
    "recent_form_edge_case_analysis.py",
    "visualize_calibration.py",
    "migrate_data_pipeline.py",

    # Temporary documentation files
    "CLEAN_SHEET_FIX_SUMMARY.md",
    "clean_sheet_model_diagnosis_report.md",
    "MODEL_VALIDATION_REPORT.md",
    "VALIDATION_EXECUTIVE_SUMMARY.md",

    # Temporary data visualizations
    "data/correlation_matrix.png",
    "data/eda_visualizations.png",
    "data/target_distributions.png",
    "data/model_performance_summary.csv",

    # Source analysis/verification scripts
    "src/diagnose_clean_sheet_issue.py",
    "src/analyze_target_distributions.py",
    "src/analyze_clean_sheets.py",
    "src/verify_lstm_results.py",
    "src/quick_lstm_verification.py",
    "src/eda_for_lstm.py",

    # Old test files (keeping test_critical_fixes.py)
    "tests/test_bug_fixes.py",
    "tests/test_milp_only.py",
    "tests/test_data_validation.py",
    "tests/test_milp_myteam.py",
]

# Keep these important files
KEEP_FILES = [
    "README.md",
    "CLAUDE.md",
    "FIX_TRACKER.md",
    "COMPLETION_SUMMARY.md",
    "LSTM_ANALYSIS.md",
    "tests/test_critical_fixes.py",
    "tests/test_optimizer.py",
    "tests/test_transfer_strategy.py",
    "tests/test_team_id_fetching.py",
    "tests/test_model_validation.py",
    "tests/test_strategic_chips.py",
]

def main():
    """Remove temporary files from the repository."""
    repo_root = Path(__file__).parent
    removed_count = 0
    not_found_count = 0

    print("🧹 Cleaning up temporary files...\n")

    for file_path_str in TEMP_FILES:
        file_path = repo_root / file_path_str

        if file_path.exists():
            if file_path.is_file():
                file_path.unlink()
                print(f"✓ Removed: {file_path_str}")
                removed_count += 1
            elif file_path.is_dir():
                shutil.rmtree(file_path)
                print(f"✓ Removed directory: {file_path_str}")
                removed_count += 1
        else:
            print(f"⊘ Not found: {file_path_str}")
            not_found_count += 1

    print(f"\n📊 Summary:")
    print(f"  ✓ Removed: {removed_count} files/directories")
    print(f"  ⊘ Not found: {not_found_count} files/directories")

    print(f"\n📝 Kept important files:")
    for keep_file in KEEP_FILES:
        keep_path = repo_root / keep_file
        if keep_path.exists():
            print(f"  ✓ {keep_file}")

    print("\n✅ Cleanup complete!")
    print("\nTo undo changes, use git:")
    print("  git checkout -- <filename>")
    print("  git clean -fd  # Remove untracked files")

if __name__ == "__main__":
    main()