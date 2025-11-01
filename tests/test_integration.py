"""
Integration test for critical FPL workflow.
Tests the complete end-to-end pipeline with real API calls.

This test validates:
1. fetch command - fetches data and retrains models
2. my-team command - analyzes specific team
3. quick-build command - builds optimal team

Run with: uv run pytest tests/test_integration.py -v
"""

import subprocess
import json
import os
from pathlib import Path


def run_command(cmd):
    """Run a CLI command and return result."""
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent
    )
    return result


class TestCriticalWorkflow:
    """Test the critical FPL workflow that is used regularly."""

    def test_1_fetch_command(self):
        """Test fetch command - fetches data and retrains models."""
        print("\n=== Testing: uv run fpl.py fetch ===")
        result = run_command("uv run fpl.py fetch")

        # Check command executed without errors
        assert result.returncode == 0, f"Fetch failed with error:\n{result.stderr}"

        # Verify output contains expected information
        output = result.stdout + result.stderr
        print(f"Output:\n{output}")

        # Check that data was fetched
        assert "fetch" in output.lower() or "data" in output.lower(), \
            "Fetch command should mention data fetching"

        # Verify models directory exists and has trained models
        models_dir = Path(__file__).parent.parent / "models"
        assert models_dir.exists(), "Models directory should exist after fetch"

        # Check for LSTM models
        lstm_dir = models_dir / "lstm"
        if lstm_dir.exists():
            assert len(list(lstm_dir.iterdir())) > 0, "LSTM directory should contain model files"
            print("✓ LSTM models found")

        # Check for XGBoost models
        xgboost_dir = models_dir / "xgboost"
        if xgboost_dir.exists():
            assert len(list(xgboost_dir.iterdir())) > 0, "XGBoost directory should contain model files"
            print("✓ XGBoost models found")

        # Verify database exists
        db_path = Path(__file__).parent.parent / "data" / "fpl_data.db"
        assert db_path.exists(), "Database should exist after fetch"
        print("✓ Database exists")

        print("✓ Fetch command completed successfully")

    def test_2_my_team_command(self):
        """Test my-team command with team ID 7954125."""
        print("\n=== Testing: uv run fpl.py my-team 7954125 ===")
        result = run_command("uv run fpl.py my-team 7954125")

        # Check command executed without errors
        assert result.returncode == 0, f"my-team failed with error:\n{result.stderr}"

        output = result.stdout + result.stderr
        print(f"Output:\n{output}")

        # Verify output contains team analysis information
        # Should have some player information or team stats
        assert len(output) > 100, "my-team should produce substantial output"

        # Check for common FPL terms that should appear in team analysis
        output_lower = output.lower()
        fpl_terms = ["player", "team", "point", "transfer", "captain"]
        has_fpl_content = any(term in output_lower for term in fpl_terms)
        assert has_fpl_content, "Output should contain FPL-related content"

        print("✓ my-team command completed successfully")

    def test_3_quick_build_command(self):
        """Test quick-build command."""
        print("\n=== Testing: uv run fpl.py quick-build ===")
        result = run_command("uv run fpl.py quick-build")

        # Check command executed without errors
        assert result.returncode == 0, f"quick-build failed with error:\n{result.stderr}"

        output = result.stdout + result.stderr
        print(f"Output:\n{output}")

        # Verify output contains team building information
        assert len(output) > 100, "quick-build should produce substantial output"

        # Check for team-related content
        output_lower = output.lower()
        team_terms = ["team", "player", "formation", "budget", "cost"]
        has_team_content = any(term in output_lower for term in team_terms)
        assert has_team_content, "Output should contain team building content"

        # Verify positions are mentioned (GK, DEF, MID, FWD)
        positions = ["gk", "def", "mid", "fwd"]
        has_positions = any(pos in output_lower for pos in positions)
        assert has_positions, "Output should mention player positions"

        print("✓ quick-build command completed successfully")

    def test_4_critical_files_exist(self):
        """Verify critical files and directories exist."""
        print("\n=== Verifying critical files ===")

        repo_root = Path(__file__).parent.parent

        # Critical files
        critical_files = [
            "fpl.py",
            "src/main.py",
            "src/data/fpl_api.py",
            "src/data/odds_api.py",
            "src/data/data_merger.py",
            "src/models/lstm_scorer.py",
            "src/models/xgboost_scorer.py",
            "src/models/train_lstm.py",
            "src/models/train_xgboost.py",
            "config/scoring_weights.json",
            "config/xgboost_params.json",
        ]

        for file_path in critical_files:
            full_path = repo_root / file_path
            assert full_path.exists(), f"Critical file missing: {file_path}"
            print(f"✓ {file_path}")

        # Critical directories
        critical_dirs = [
            "src/data",
            "src/models",
            "config",
            "data",
        ]

        for dir_path in critical_dirs:
            full_path = repo_root / dir_path
            assert full_path.exists(), f"Critical directory missing: {dir_path}"
            assert full_path.is_dir(), f"Should be a directory: {dir_path}"
            print(f"✓ {dir_path}/")

        print("✓ All critical files and directories exist")


if __name__ == "__main__":
    """Run tests manually if needed."""
    import pytest
    pytest.main([__file__, "-v"])
